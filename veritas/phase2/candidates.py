"""Edge candidate generation — the blocking layer.

All-pairs over 1,872 nodes is 1,751,256 comparisons. At LLM prices that is
roughly $170 per full pass, and it would be ~99.9% neutral pairs. Blocking is
what makes relation classification affordable, and its only real risk is
dropping a true contradiction, so it is built as a **union of independent
recall-oriented lanes** rather than a single filter chain. A filter chain fails
closed on every stage; a union fails open, which is the correct direction when
recall is the thing you cannot buy back later.

  Lane A  embedding kNN            the backbone: paraphrases, near-duplicates
  Lane B  polarity opposition      guarantees the 125 negate nodes are retained
  Lane C  qualifier conflict       numeric_disagreement + scope_mismatch pool
  Lane D  numeric/lexical overlap  pairs the embedding misses (shared HR, trial)

Lane C is nearly free and unusually high-precision. Phase 1's canonicalization
gate already refused 639 merges on conflicting `effect_size`, 97 on
`population`, 100 on `dose` and 11 on `timeframe` — pairs similar enough to
nearly merge, blocked only by a conflicting qualifier. That is the definition of
a contradiction candidate, and Phase 1 discarded the list. This lane recovers it.

Topic is a *soft* signal, not a filter. Measured on the shipped graph, a hard
same-topic filter takes candidates from 18,229 to 9,929 — a further 1.8x for the
loss of 46% of candidates — and cross-topic contradictions are real here (a
marine omega-3 trial measuring fractures is filed under `vitamin_d` because it
came from the VITAL query). See `Phase2Settings.hard_topic_filter`.
"""

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any

from veritas.contracts import ClaimNode
from veritas.logging import get_logger
from veritas.phase2.config import Phase2Settings
from veritas.phase2.nodeindex import NodeIndex

log = get_logger(__name__)

# Qualifier keys whose disagreement marks a pair as a contradiction candidate.
# Mirrors Phase 1's `CONFLICTING_QUALIFIERS`; `comparator` and `measurement` are
# excluded there and here because they are phrased differently for the same
# thing ("placebo" vs "control") far too often to carry signal.
CONFLICT_KEYS = ("effect_size", "population", "dose", "timeframe")

Lane = str
LANES: tuple[Lane, ...] = ("knn", "polarity", "qualifier", "lexical")


@dataclass(frozen=True, order=True)
class CandidatePair:
    """One unordered pair proposed for relation classification.

    `src`/`dst` are stored in sorted order so a pair proposed by two lanes is
    the same object, and so output ordering is deterministic.
    """

    src: str
    dst: str
    lanes: frozenset[Lane] = field(compare=False, default=frozenset())
    similarity: float = field(compare=False, default=0.0)

    @staticmethod
    def of(a: str, b: str, lane: Lane, similarity: float = 0.0) -> "CandidatePair":
        low, high = (a, b) if a <= b else (b, a)
        return CandidatePair(low, high, frozenset({lane}), similarity)

    def merged_with(self, other: "CandidatePair") -> "CandidatePair":
        return CandidatePair(
            self.src,
            self.dst,
            self.lanes | other.lanes,
            max(self.similarity, other.similarity),
        )

    @property
    def key(self) -> tuple[str, str]:
        return (self.src, self.dst)


@dataclass
class BlockingReport:
    total_nodes: int
    eligible_nodes: int
    fragments_excluded: int
    all_pairs: int
    candidates: int
    reduction_factor: float
    per_lane: dict[str, int] = field(default_factory=dict)
    lane_unique_contribution: dict[str, int] = field(default_factory=dict)
    dropped_by_topic_filter: int = 0

    def as_dict(self) -> dict[str, Any]:
        return {
            "total_nodes": self.total_nodes,
            "eligible_nodes": self.eligible_nodes,
            "fragments_excluded": self.fragments_excluded,
            "all_pairs": self.all_pairs,
            "candidates": self.candidates,
            "reduction_factor": round(self.reduction_factor, 1),
            "per_lane": dict(sorted(self.per_lane.items())),
            "lane_unique_contribution": dict(sorted(self.lane_unique_contribution.items())),
            "dropped_by_topic_filter": self.dropped_by_topic_filter,
        }


def qualifiers_conflict(a: dict[str, Any], b: dict[str, Any]) -> str | None:
    """First conflicting qualifier key, or None.

    Reimplemented here rather than imported from Phase 1's canonicalization
    module: Phase 2 must not depend on Phase 1 internals, only on the frozen
    contract. The semantics are deliberately identical — a qualifier present on
    only one side is not a conflict, since abstracts routinely omit a population
    that is obvious in context.
    """
    from veritas.phase2.nodeindex import numbers_in

    for key in CONFLICT_KEYS:
        left, right = a.get(key), b.get(key)
        if not left or not right:
            continue
        left_s, right_s = str(left).strip().lower(), str(right).strip().lower()
        left_n, right_n = numbers_in(left_s), numbers_in(right_s)
        if left_n and right_n:
            if left_n != right_n:
                return key
            continue
        if left_s != right_s and left_s not in right_s and right_s not in left_s:
            return key
    return None


class CandidateGenerator:
    """Builds the candidate set. Pure over its inputs; deterministic."""

    def __init__(
        self,
        index: NodeIndex,
        settings: Phase2Settings,
        *,
        neighbors_of: Callable[[str, int], list[ClaimNode]],
    ) -> None:
        self.index = index
        self.settings = settings
        # Injected rather than taking a RetrievalService, so tests can drive the
        # blocker without a FAISS index.
        self._neighbors_of = neighbors_of

    # -- lanes --------------------------------------------------------------

    def _lane_knn(self, node_ids: list[str]) -> list[CandidatePair]:
        """Lane A: embedding neighbours via the contract's blocking method."""
        out: list[CandidatePair] = []
        eligible = set(node_ids)
        for node_id in node_ids:
            for neighbour in self._neighbors_of(node_id, self.settings.knn_k):
                if neighbour.node_id == node_id or neighbour.node_id not in eligible:
                    continue
                similarity = self._similarity(node_id, neighbour.node_id)
                if similarity < self.settings.knn_min_similarity:
                    continue
                out.append(CandidatePair.of(node_id, neighbour.node_id, "knn", similarity))
        return out

    def _lane_polarity(self, node_ids: list[str]) -> list[CandidatePair]:
        """Lane B: every negate node paired with its neighbours.

        Runs without the similarity floor lane A applies. A negation is often
        phrased differently enough from the claim it denies to fall below the
        threshold, and these are exactly the pairs the system exists to find, so
        they are not allowed to depend on clearing a similarity bar.
        """
        eligible = set(node_ids)
        negates = [n for n in node_ids if self.index[n].polarity == "negate"]
        out: list[CandidatePair] = []
        for node_id in negates:
            for neighbour in self._neighbors_of(node_id, self.settings.polarity_lane_k):
                other = neighbour.node_id
                if other == node_id or other not in eligible:
                    continue
                if self.index[other].polarity == "negate":
                    # Two null results agreeing is not a contradiction candidate;
                    # lane A will still catch them if they are similar enough.
                    continue
                out.append(
                    CandidatePair.of(node_id, other, "polarity", self._similarity(node_id, other))
                )
        return out

    def _lane_qualifier(self, node_ids: list[str]) -> list[CandidatePair]:
        """Lane C: pairs whose stated qualifiers conflict AND are about the same thing.

        The relatedness test is the load-bearing part. A first version accepted
        any single shared salient term, which emitted 16,699 pairs — larger than
        the kNN backbone — because two unrelated claims both mentioning
        "cholesterol" with different populations look like a scope mismatch.
        They are not; they are two unrelated claims. Relatedness now requires
        genuine topical overlap (Jaccard over salient terms) on top of a shared
        topic, which is what makes this lane high-precision rather than a second
        exhaustive scan.
        """
        with_quals = [n for n in node_ids if self.index[n].qualifiers]
        out: list[CandidatePair] = []
        for i, a in enumerate(with_quals):
            fa = self.index[a]
            for b in with_quals[i + 1 :]:
                fb = self.index[b]
                if qualifiers_conflict(fa.qualifiers, fb.qualifiers) is None:
                    continue
                if not self._topically_related(fa, fb):
                    continue
                out.append(CandidatePair.of(a, b, "qualifier", self._similarity(a, b)))
        return out

    def _topically_related(self, fa: Any, fb: Any) -> bool:
        """Same topic, plus non-trivial salient-term overlap."""
        if fa.topic is None or fa.topic != fb.topic:
            return False
        if not fa.terms or not fb.terms:
            return False
        overlap = len(fa.terms & fb.terms)
        if overlap < self.settings.qualifier_lane_min_shared_terms:
            return False
        jaccard = overlap / len(fa.terms | fb.terms)
        return jaccard >= self.settings.qualifier_lane_min_jaccard

    def _lane_lexical(self, node_ids: list[str]) -> list[CandidatePair]:
        """Lane D: shared numeric literals — pairs the embedding misses.

        Two claims reporting the same hazard ratio, or the same trial size, are
        very likely about the same finding even when phrased so differently that
        cosine similarity is unremarkable.
        """
        by_number: dict[str, list[str]] = {}
        for node_id in node_ids:
            for number in self.index[node_id].numbers:
                try:
                    value = float(number)
                except ValueError:
                    continue
                # Small integers are noise: counts, years, section numbers.
                if value < 2 or (value == int(value) and value < 100):
                    continue
                by_number.setdefault(number, []).append(node_id)

        out: list[CandidatePair] = []
        for _number, members in sorted(by_number.items()):
            if len(members) < 2 or len(members) > 40:
                # A number shared by 40+ nodes is boilerplate, not a signal.
                continue
            for i, a in enumerate(sorted(members)):
                emitted = 0
                for b in sorted(members)[i + 1 :]:
                    if emitted >= self.settings.lexical_lane_max_per_node:
                        break
                    similarity = self._similarity(a, b)
                    if similarity < self.settings.lexical_lane_min_similarity:
                        continue
                    out.append(CandidatePair.of(a, b, "lexical", similarity))
                    emitted += 1
        return out

    # -- similarity ---------------------------------------------------------

    _similarity_fn: Callable[[str, str], float] | None = None

    def set_similarity(self, fn: Callable[[str, str], float]) -> None:
        """Inject a similarity function. Without one, similarity reads 0.0.

        Kept optional so the blocker is usable (and testable) with no embedding
        model loaded; lanes B/C/D do not require it.
        """
        self._similarity_fn = fn

    def _similarity(self, a: str, b: str) -> float:
        return self._similarity_fn(a, b) if self._similarity_fn is not None else 0.0

    # -- driver -------------------------------------------------------------

    def generate(self) -> tuple[list[CandidatePair], BlockingReport]:
        include_fragments = not self.settings.exclude_fragments
        node_ids = self.index.ids(include_fragments=include_fragments)
        total = len(self.index)
        fragments_excluded = total - len(node_ids)

        lane_results: dict[str, list[CandidatePair]] = {
            "knn": self._lane_knn(node_ids),
            "polarity": self._lane_polarity(node_ids),
            "qualifier": self._lane_qualifier(node_ids),
            "lexical": self._lane_lexical(node_ids),
        }

        merged: dict[tuple[str, str], CandidatePair] = {}
        for lane in LANES:
            for pair in lane_results[lane]:
                existing = merged.get(pair.key)
                merged[pair.key] = pair if existing is None else existing.merged_with(pair)

        dropped_by_topic = 0
        if self.settings.hard_topic_filter:
            kept: dict[tuple[str, str], CandidatePair] = {}
            for key, pair in merged.items():
                ta, tb = self.index[pair.src].topic, self.index[pair.dst].topic
                if ta is not None and ta == tb:
                    kept[key] = pair
                else:
                    dropped_by_topic += 1
            merged = kept

        candidates = sorted(merged.values())

        # A lane's unique contribution is what would be lost if it were removed
        # — the number that justifies keeping it, as opposed to its raw size.
        unique: dict[str, int] = {}
        for lane in LANES:
            unique[lane] = sum(1 for p in candidates if p.lanes == {lane})

        n = len(node_ids)
        all_pairs = n * (n - 1) // 2
        report = BlockingReport(
            total_nodes=total,
            eligible_nodes=n,
            fragments_excluded=fragments_excluded,
            all_pairs=all_pairs,
            candidates=len(candidates),
            reduction_factor=(all_pairs / len(candidates)) if candidates else 0.0,
            per_lane={lane: len({p.key for p in lane_results[lane]}) for lane in LANES},
            lane_unique_contribution=unique,
            dropped_by_topic_filter=dropped_by_topic,
        )
        return candidates, report


def exhaustive_pairs(node_ids: Iterable[str]) -> list[CandidatePair]:
    """Every unordered pair — the ground-truth denominator for recall."""
    ordered = sorted(node_ids)
    return [
        CandidatePair.of(a, b, "exhaustive")
        for i, a in enumerate(ordered)
        for b in ordered[i + 1 :]
    ]


__all__ = [
    "CONFLICT_KEYS",
    "LANES",
    "BlockingReport",
    "CandidateGenerator",
    "CandidatePair",
    "exhaustive_pairs",
    "qualifiers_conflict",
]
