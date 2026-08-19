"""M6 clustering evaluation: B-cubed, over-merge rate, and a threshold sweep."""

import json
from pathlib import Path
from typing import Any

from veritas.config import Settings
from veritas.evaluation.metrics import bcubed, over_merge_rate
from veritas.logging import get_logger
from veritas.store import CorpusStore

log = get_logger(__name__)


def load_pairs(path: Path) -> list[tuple[str, str, bool]]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return [(p["a"], p["b"], bool(p["same"])) for p in payload["pairs"]]


def load_pairs_with_strata(path: Path) -> list[dict[str, Any]]:
    payload: dict[str, Any] = json.loads(Path(path).read_text(encoding="utf-8"))
    pairs: list[dict[str, Any]] = payload["pairs"]
    return pairs


def assignment_from_store(store: CorpusStore) -> dict[str, str]:
    """raw_claim_id -> node_id, the clustering actually produced."""
    assignment: dict[str, str] = {}
    for node in store.iter_claim_nodes():
        for member in node.member_raw_claim_ids:
            assignment[member] = node.node_id
    return assignment


def _sweep(
    settings: Settings, store: CorpusStore, pairs: list[tuple[str, str, bool]]
) -> list[dict[str, Any]]:
    """Re-cluster at several thresholds to show the precision/over-merge tradeoff."""
    import numpy as np

    from veritas.canonicalize.cluster import cluster_claims
    from veritas.canonicalize.pipeline import _claim_embedding_text
    from veritas.retrieval.embeddings import Embedder

    claims = list(store.iter_raw_claims())
    embedder = Embedder(settings.embedding_model, seed=settings.seed)
    vectors = embedder.encode_passages(
        [_claim_embedding_text(c.text, c.qualifiers) for c in claims]
    )
    vectors = np.asarray(vectors, dtype="float32")

    rows = []
    for threshold in (0.75, 0.80, 0.85, 0.90, 0.95):
        nodes, report, _ = cluster_claims(
            claims,
            vectors,
            blocking_k=settings.blocking_k,
            blocking_min_similarity=settings.blocking_min_similarity,
            equivalence_threshold=threshold,
        )
        assignment = {
            member: node.node_id
            for node in nodes
            for member in node.member_raw_claim_ids
        }
        precision, recall, f1 = bcubed(assignment, pairs)
        rows.append(
            {
                "equivalence_threshold": threshold,
                "nodes": report.nodes,
                "bcubed_precision": round(precision, 4),
                "bcubed_recall": round(recall, 4),
                "bcubed_f1": round(f1, 4),
                "over_merge_rate": round(over_merge_rate(assignment, pairs), 4),
            }
        )
    return rows


def run_clustering_eval(settings: Settings) -> dict[str, Any]:
    store = CorpusStore(settings.corpus_db)
    try:
        path = settings.gold_dir / "clustering_pairs.json"
        pairs = load_pairs(path)
        raw = load_pairs_with_strata(path)
        assignment = assignment_from_store(store)
        if not assignment:
            raise RuntimeError("no claim nodes; run `veritas canonicalize` first")

        covered = [p for p in pairs if p[0] in assignment and p[1] in assignment]
        precision, recall, f1 = bcubed(assignment, pairs)

        # Per-stratum over-merge: the adversarial strata are where a permissive
        # clusterer does its damage, so they are reported separately rather than
        # averaged into one number.
        by_stratum: dict[str, dict[str, Any]] = {}
        for stratum in sorted({p["stratum"] for p in raw}):
            subset = [
                (p["a"], p["b"], bool(p["same"])) for p in raw if p["stratum"] == stratum
            ]
            sp, sr, sf = bcubed(assignment, subset)
            by_stratum[stratum] = {
                "pairs": len(subset),
                "same_pairs": sum(1 for p in subset if p[2]),
                "bcubed_precision": round(sp, 4),
                "bcubed_recall": round(sr, 4),
                "bcubed_f1": round(sf, 4),
                "over_merge_rate": round(over_merge_rate(assignment, subset), 4),
            }

        return {
            "config_hash": settings.config_hash,
            "equivalence_threshold": settings.equivalence_threshold,
            "gold_pairs": len(pairs),
            "pairs_covered_by_clustering": len(covered),
            "same_pairs": sum(1 for p in pairs if p[2]),
            "bcubed_precision": round(precision, 4),
            "bcubed_recall": round(recall, 4),
            "bcubed_f1": round(f1, 4),
            "over_merge_rate": round(over_merge_rate(assignment, pairs), 4),
            "by_stratum": by_stratum,
            "threshold_sweep": _sweep(settings, store, pairs),
        }
    finally:
        store.close()


__all__ = ["assignment_from_store", "load_pairs", "run_clustering_eval"]
