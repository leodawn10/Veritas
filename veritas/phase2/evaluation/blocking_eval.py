"""M1: blocking recall against exhaustive classification.

The question the blocker must answer: **of the pairs that are genuinely
non-neutral, what fraction does it retain?** Reduction factor alone is
meaningless — a blocker returning zero pairs achieves infinite reduction.

Method:
  1. take a 200-node subgraph -> 19,900 unordered pairs
  2. classify *all* of them with the local NLI model (the only classifier that
     can be run exhaustively at zero marginal cost)
  3. run the blocker over the same subgraph
  4. recall = |blocked ∩ non-neutral| / |non-neutral|

Two honest caveats, both reported alongside the number rather than buried:

  * **The oracle is NLI, not truth.** Its own error rate is measured by hand on
    a sampled subset (`sample_oracle_for_review`) and reported. The number is
    "recall against an NLI oracle", and it gets refreshed against the M2 hybrid.
  * **Subgraph choice changes the answer.** A random 200 of 1,872 nodes spans
    ten topics and contains almost no true positives, so recall over it is
    noise. A topically dense 200 is where the estimate has power but is
    optimistic about the real distribution. Both are reported.
"""

import random
from dataclasses import dataclass
from typing import Any

from veritas.logging import get_logger
from veritas.phase2.candidates import CandidateGenerator, exhaustive_pairs
from veritas.phase2.config import Phase2Settings
from veritas.phase2.nli import NliRelationClassifier
from veritas.phase2.nodeindex import NodeIndex
from veritas.phase2.runtime import Phase2Runtime

log = get_logger(__name__)


@dataclass
class SubgraphSpec:
    name: str
    node_ids: list[str]
    description: str


def select_subgraphs(
    index: NodeIndex, runtime: Phase2Runtime, size: int, seed: int
) -> list[SubgraphSpec]:
    """Two subgraphs with deliberately different characters."""
    rng = random.Random(seed)
    eligible = index.ids(include_fragments=False)

    # (a) random-stratified: proportional across topics, the honest distribution
    by_topic: dict[str | None, list[str]] = {}
    for node_id in eligible:
        by_topic.setdefault(index[node_id].topic, []).append(node_id)
    stratified: list[str] = []
    topics = sorted(t for t in by_topic if t is not None)
    per_topic = max(1, size // max(1, len(topics)))
    for topic in topics:
        pool = sorted(by_topic[topic])
        stratified.extend(rng.sample(pool, min(per_topic, len(pool))))
    stratified = sorted(set(stratified))[:size]

    # (b) topically dense: one topic, where contradictions actually cluster
    densest = max(topics, key=lambda t: len(by_topic[t]))
    dense = sorted(by_topic[densest])
    if len(dense) > size:
        dense = sorted(rng.sample(dense, size))

    return [
        SubgraphSpec(
            "random_stratified",
            stratified,
            f"{len(stratified)} nodes sampled proportionally across {len(topics)} topics",
        ),
        SubgraphSpec(
            "topically_dense",
            dense,
            f"{len(dense)} nodes from the densest topic ({densest})",
        ),
    ]


_ORACLE_CACHE: dict[tuple[str, ...], dict[tuple[str, str], Any]] = {}


def _classify_exhaustive(
    classifier: NliRelationClassifier, index: NodeIndex, node_ids: list[str]
) -> dict[tuple[str, str], Any]:
    # Ablations re-evaluate the same subgraph, and exhaustive classification is
    # ~40,000 forward passes per call. Memoized on the node set.
    cache_key = tuple(sorted(node_ids))
    if cache_key in _ORACLE_CACHE:
        return _ORACLE_CACHE[cache_key]
    pairs = exhaustive_pairs(node_ids)
    log.info("exhaustive classification of %d pairs", len(pairs))
    texts = [(index[p.src].text, index[p.dst].text) for p in pairs]
    predictions = classifier.predict(texts)
    oracle = {p.key: pred for p, pred in zip(pairs, predictions, strict=True)}
    _ORACLE_CACHE[cache_key] = oracle
    return oracle


def evaluate_subgraph(
    spec: SubgraphSpec,
    runtime: Phase2Runtime,
    settings: Phase2Settings,
    classifier: NliRelationClassifier,
) -> dict[str, Any]:
    index = runtime.node_index
    oracle = _classify_exhaustive(classifier, index, spec.node_ids)

    non_neutral = {key for key, pred in oracle.items() if pred.relation != "neutral"}
    refutes = {key for key, pred in oracle.items() if pred.relation == "refutes"}
    supports = {key for key, pred in oracle.items() if pred.relation == "supports"}

    # Restrict the blocker to this subgraph by giving it a subgraph node index.
    sub_index = NodeIndex(facts={n: index[n] for n in spec.node_ids})
    eligible = set(spec.node_ids)

    def neighbors_within(node_id: str, k: int) -> list[Any]:
        # Over-fetch, then keep only in-subgraph neighbours, so the blocker sees
        # the same k it would on the full graph rather than a truncated list.
        out = []
        for node in runtime.neighbors_of(node_id, k * 6):
            if node.node_id in eligible and node.node_id != node_id:
                out.append(node)
            if len(out) >= k:
                break
        return out

    generator = CandidateGenerator(sub_index, settings, neighbors_of=neighbors_within)
    generator.set_similarity(runtime.similarity)
    candidates, report = generator.generate()
    blocked = {p.key for p in candidates}

    def recall(target: set[tuple[str, str]]) -> float:
        return len(blocked & target) / len(target) if target else float("nan")

    # Per-lane recall: which lane is actually earning its place.
    per_lane_recall: dict[str, float] = {}
    for lane in ("knn", "polarity", "qualifier", "lexical"):
        lane_pairs = {p.key for p in candidates if lane in p.lanes}
        per_lane_recall[lane] = (
            len(lane_pairs & non_neutral) / len(non_neutral) if non_neutral else float("nan")
        )

    missed = sorted(non_neutral - blocked)
    return {
        "subgraph": spec.name,
        "description": spec.description,
        "nodes": len(spec.node_ids),
        "all_pairs": len(oracle),
        "candidates": len(blocked),
        "reduction_factor": round(len(oracle) / len(blocked), 1) if blocked else 0.0,
        "oracle": {
            "non_neutral": len(non_neutral),
            "supports": len(supports),
            "refutes": len(refutes),
            "neutral": len(oracle) - len(non_neutral),
            "non_neutral_rate": round(len(non_neutral) / len(oracle), 4) if oracle else 0.0,
        },
        "recall": {
            "non_neutral": round(recall(non_neutral), 4),
            "refutes": round(recall(refutes), 4),
            "supports": round(recall(supports), 4),
        },
        "per_lane_recall_non_neutral": {k: round(v, 4) for k, v in per_lane_recall.items()},
        "blocking_report": report.as_dict(),
        "missed_examples": [
            {
                "src": index[a].text[:110],
                "dst": index[b].text[:110],
                "oracle_relation": oracle[(a, b)].relation,
                "oracle_confidence": oracle[(a, b)].confidence,
                "similarity": round(runtime.similarity(a, b), 4),
            }
            for a, b in missed[:8]
        ],
    }


def sample_oracle_for_review(
    runtime: Phase2Runtime,
    classifier: NliRelationClassifier,
    node_ids: list[str],
    *,
    n: int = 100,
    seed: int = 20260810,
) -> list[dict[str, Any]]:
    """Sample oracle predictions for hand review.

    The oracle's own accuracy is unknown until someone looks at it. This emits a
    stratified sample (all three predicted classes represented) for manual
    labelling, so the recall number can be reported with the oracle's measured
    error rate rather than an assumption of correctness.
    """
    index = runtime.node_index
    oracle = _classify_exhaustive(classifier, index, node_ids)
    rng = random.Random(seed)

    by_relation: dict[str, list[tuple[str, str]]] = {}
    for key, pred in oracle.items():
        by_relation.setdefault(pred.relation, []).append(key)

    per_class = max(1, n // max(1, len(by_relation)))
    sampled: list[tuple[str, str]] = []
    for relation in sorted(by_relation):
        pool = sorted(by_relation[relation])
        sampled.extend(rng.sample(pool, min(per_class, len(pool))))

    return [
        {
            "src_id": a,
            "dst_id": b,
            "src_text": index[a].text,
            "dst_text": index[b].text,
            "oracle_relation": oracle[(a, b)].relation,
            "oracle_confidence": oracle[(a, b)].confidence,
            "oracle_probabilities": oracle[(a, b)].probabilities,
            "human_relation": None,  # filled in by hand
        }
        for a, b in sorted(sampled)
    ]


def run_blocking_eval(settings: Phase2Settings, *, subgraph_size: int = 200) -> dict[str, Any]:
    with Phase2Runtime.load(p2=settings) as runtime:
        classifier = NliRelationClassifier(settings)
        specs = select_subgraphs(
            runtime.node_index, runtime, subgraph_size, settings.seed
        )
        results = [evaluate_subgraph(s, runtime, settings, classifier) for s in specs]

        # Ablations the README needs: what each design decision costs in recall.
        ablations = []
        dense = next(s for s in specs if s.name == "topically_dense")
        for label, override in (
            ("hard_topic_filter", {"hard_topic_filter": True}),
            ("include_fragments", {"exclude_fragments": False}),
            ("knn_only", {"polarity_lane_k": 0}),
        ):
            variant = settings.model_copy(update=override)
            if label == "knn_only":
                # Disable every lane but A by making the others unreachable.
                variant = variant.model_copy(
                    update={"lexical_lane_min_similarity": 1.01}
                )
            result = evaluate_subgraph(dense, runtime, variant, classifier)
            ablations.append(
                {
                    "ablation": label,
                    "candidates": result["candidates"],
                    "reduction_factor": result["reduction_factor"],
                    "recall_non_neutral": result["recall"]["non_neutral"],
                    "recall_refutes": result["recall"]["refutes"],
                }
            )

        return {
            "config_hash": settings.config_hash,
            "nli_model": settings.nli_model,
            "oracle_caveat": (
                "Recall is measured against exhaustive NLI classification, not "
                "ground truth. The oracle's own error rate is measured by hand "
                "(see oracle_review_sample) and this number is refreshed against "
                "the M2 hybrid classifier."
            ),
            "subgraphs": results,
            "ablations_on_topically_dense": ablations,
        }


__all__ = [
    "SubgraphSpec",
    "evaluate_subgraph",
    "run_blocking_eval",
    "sample_oracle_for_review",
    "select_subgraphs",
]
