"""M4: transparent, feature-based source credibility and belief aggregation.

No opaque LLM score. Every component of a source's weight is a named feature
with a stated contribution, so a user who disagrees with a ranking can see
exactly which feature produced it. "The model said 0.7" is not an explanation,
and a credibility score that cannot be argued with is a credibility score that
cannot be corrected.

Features, all read from the frozen contract's `Source`:

  source_type   peer_reviewed > gov > preprint > news/other
  venue         known-rigorous venues get a bounded bump
  recency       newer work weighted slightly higher, saturating
  citations     `metadata.cited_by_count`, log-scaled
  corroboration how often this source's claims are supported vs refuted by
                *independent* sources — the only feature computed from the graph

The correlated-sources problem is handled explicitly. Five blogs citing one
paper are one piece of evidence, not five: `independence.py` groups sources into
correlation clusters and aggregation counts each cluster once.
"""

import math
from dataclasses import dataclass, field
from datetime import date
from typing import Any

from veritas.contracts import ClaimEdge, ClaimGraph, ClaimNode, Source
from veritas.logging import get_logger

log = get_logger(__name__)

# Base weight by source type. The spread is deliberate and defensible: a
# peer-reviewed trial is not twice as trustworthy as a blog post, it is
# categorically different evidence, but a preprint is genuinely close to a
# journal article in this domain.
SOURCE_TYPE_PRIOR: dict[str, float] = {
    "peer_reviewed": 0.85,
    "gov": 0.80,
    "preprint": 0.60,
    "news": 0.35,
    "blog": 0.25,
    "other": 0.40,
}

# Feature weights. They sum to 1.0 so the final score stays in [0, 1] and each
# feature's share of the outcome is readable off this table.
FEATURE_WEIGHTS: dict[str, float] = {
    "source_type": 0.45,
    "citations": 0.20,
    "recency": 0.15,
    "venue": 0.10,
    "corroboration": 0.10,
}

# Venues whose editorial standards are strong enough to shift a score. Kept
# short and explicit rather than scraped: a hidden venue list is exactly the
# kind of unauditable judgement this module exists to avoid.
HIGH_RIGOR_VENUE_MARKERS = (
    "cochrane",
    "lancet",
    "new england journal",
    "bmj",
    "jama",
    "annals of internal medicine",
    "circulation",
    "nature",
    "science",
)

CITATION_SATURATION = 100.0
RECENCY_HALF_LIFE_YEARS = 10.0


@dataclass(frozen=True)
class CredibilityFeatures:
    """One source's features and the score they produce. Fully auditable."""

    source_id: str
    source_type: str
    source_type_score: float
    citation_score: float
    recency_score: float
    venue_score: float
    corroboration_score: float
    score: float
    explanation: dict[str, float] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "source_id": self.source_id,
            "source_type": self.source_type,
            "score": round(self.score, 6),
            "features": {
                "source_type": round(self.source_type_score, 6),
                "citations": round(self.citation_score, 6),
                "recency": round(self.recency_score, 6),
                "venue": round(self.venue_score, 6),
                "corroboration": round(self.corroboration_score, 6),
            },
            "contributions": {k: round(v, 6) for k, v in sorted(self.explanation.items())},
        }


def _citation_score(source: Source) -> float:
    """Log-scaled citation count, saturating at `CITATION_SATURATION`.

    Linear citation counts would let one highly-cited review dominate every
    aggregation; log scaling keeps the signal while bounding its influence.
    """
    raw = source.metadata.get("cited_by_count", 0)
    try:
        count = max(0, int(raw))
    except (TypeError, ValueError):
        return 0.0
    return min(1.0, math.log1p(count) / math.log1p(CITATION_SATURATION))


def _recency_score(source: Source, *, today: date | None = None) -> float:
    """Exponential decay on age. Neutral (0.5) when the date is unknown.

    Unknown is deliberately neutral rather than 0: penalizing a missing date
    would silently down-weight every source whose metadata happens to be thin,
    which is a property of the indexer, not of the source.
    """
    if source.published_at is None:
        return 0.5
    reference = today or date.today()
    years = max(0.0, (reference - source.published_at).days / 365.25)
    return 0.5 ** (years / RECENCY_HALF_LIFE_YEARS)


def _venue_score(source: Source) -> float:
    venue = (source.publisher or "").lower()
    return 1.0 if any(marker in venue for marker in HIGH_RIGOR_VENUE_MARKERS) else 0.5


def score_source(
    source: Source,
    *,
    corroboration: float = 0.5,
    today: date | None = None,
) -> float:
    """Credibility weight in [0, 1]. See `explain_source` for the breakdown."""
    return explain_source(source, corroboration=corroboration, today=today).score


def explain_source(
    source: Source,
    *,
    corroboration: float = 0.5,
    today: date | None = None,
) -> CredibilityFeatures:
    """Score plus every feature that produced it."""
    features = {
        "source_type": SOURCE_TYPE_PRIOR.get(source.source_type, 0.4),
        "citations": _citation_score(source),
        "recency": _recency_score(source, today=today),
        "venue": _venue_score(source),
        "corroboration": corroboration,
    }
    contributions = {k: FEATURE_WEIGHTS[k] * v for k, v in features.items()}
    return CredibilityFeatures(
        source_id=source.source_id,
        source_type=source.source_type,
        source_type_score=features["source_type"],
        citation_score=features["citations"],
        recency_score=features["recency"],
        venue_score=features["venue"],
        corroboration_score=features["corroboration"],
        score=round(sum(contributions.values()), 6),
        explanation=contributions,
    )


def corroboration_scores(graph: ClaimGraph) -> dict[str, float]:
    """How often each source's claims are supported vs refuted by *other* sources.

    Only cross-source edges count. A source corroborating itself is not
    corroboration, and in a corpus where one paper contributes several claims to
    the same node, self-agreement would otherwise inflate its weight.
    """
    node_sources = {n.node_id: set(n.source_ids) for n in graph.nodes}
    supported: dict[str, int] = {}
    refuted: dict[str, int] = {}

    for edge in graph.edges:
        if edge.relation == "neutral":
            continue
        src = node_sources.get(edge.src_node_id, set())
        dst = node_sources.get(edge.dst_node_id, set())
        for source_id in src | dst:
            others = (src | dst) - {source_id}
            if not others - {source_id}:
                continue
            # Independent means "not the same source on both ends".
            if source_id in src and source_id in dst:
                continue
            bucket = supported if edge.relation == "supports" else refuted
            bucket[source_id] = bucket.get(source_id, 0) + 1

    scores: dict[str, float] = {}
    for source in graph.sources:
        up = supported.get(source.source_id, 0)
        down = refuted.get(source.source_id, 0)
        # Neutral 0.5 with no evidence either way; Laplace-smoothed otherwise so
        # a single supporting edge does not produce a confident 1.0.
        scores[source.source_id] = (up + 1) / (up + down + 2)
    return scores


# --------------------------------------------------------------------------
# Belief aggregation
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class BeliefResult:
    """Aggregated support for one claim node."""

    node_id: str
    support: float
    """[0, 1]. Above 0.5 means net supported, below means net refuted."""
    supporting_weight: float
    refuting_weight: float
    independent_supporting_clusters: int
    independent_refuting_clusters: int
    contributing_sources: int
    explanation: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "support": round(self.support, 6),
            "supporting_weight": round(self.supporting_weight, 6),
            "refuting_weight": round(self.refuting_weight, 6),
            "independent_supporting_clusters": self.independent_supporting_clusters,
            "independent_refuting_clusters": self.independent_refuting_clusters,
            "contributing_sources": self.contributing_sources,
            "explanation": self.explanation,
        }


def aggregate_belief(
    node: ClaimNode,
    edges: list[ClaimEdge],
    credibility: dict[str, float],
    node_sources: dict[str, set[str]],
    independence: dict[str, str] | None = None,
    *,
    uniform_weights: bool = False,
) -> BeliefResult:
    """Weighted belief for one node, counting correlated sources once.

    `independence` maps source_id -> correlation-cluster id. Sources in the same
    cluster contribute once, at their best weight, because five outlets
    reporting one study are one piece of evidence.

    `uniform_weights=True` is the M4 ablation: every source counts 1.0.
    """
    independence = independence or {}

    def cluster_of(source_id: str) -> str:
        return independence.get(source_id, source_id)

    def weight_of(source_id: str) -> float:
        return 1.0 if uniform_weights else credibility.get(source_id, 0.4)

    supporting: dict[str, float] = {}
    refuting: dict[str, float] = {}
    contributors: set[str] = set()

    for edge in edges:
        if edge.relation == "neutral":
            continue
        other = (
            edge.src_node_id if edge.dst_node_id == node.node_id else edge.dst_node_id
        )
        for source_id in node_sources.get(other, set()):
            contributors.add(source_id)
            bucket = supporting if edge.relation == "supports" else refuting
            cluster = cluster_of(source_id)
            # Best weight within a cluster, not the sum — that is the whole
            # point of collapsing correlated sources.
            scaled = weight_of(source_id) * edge.confidence
            bucket[cluster] = max(bucket.get(cluster, 0.0), scaled)

    support_weight = sum(supporting.values())
    refute_weight = sum(refuting.values())
    total = support_weight + refute_weight

    if total == 0:
        support = 0.5
        explanation = "no supporting or refuting edges; belief is uninformed"
    else:
        support = support_weight / total
        explanation = (
            f"{len(supporting)} independent supporting source cluster(s) "
            f"(weight {support_weight:.2f}) vs {len(refuting)} refuting "
            f"(weight {refute_weight:.2f})"
        )

    return BeliefResult(
        node_id=node.node_id,
        support=support,
        supporting_weight=support_weight,
        refuting_weight=refute_weight,
        independent_supporting_clusters=len(supporting),
        independent_refuting_clusters=len(refuting),
        contributing_sources=len(contributors),
        explanation=explanation,
    )


def aggregate_graph(
    graph: ClaimGraph,
    credibility: dict[str, float],
    independence: dict[str, str] | None = None,
    *,
    uniform_weights: bool = False,
) -> dict[str, BeliefResult]:
    """Belief for every node in the graph."""
    node_sources = {n.node_id: set(n.source_ids) for n in graph.nodes}
    by_node: dict[str, list[ClaimEdge]] = {}
    for edge in graph.edges:
        by_node.setdefault(edge.src_node_id, []).append(edge)
        by_node.setdefault(edge.dst_node_id, []).append(edge)

    return {
        node.node_id: aggregate_belief(
            node,
            by_node.get(node.node_id, []),
            credibility,
            node_sources,
            independence,
            uniform_weights=uniform_weights,
        )
        for node in graph.nodes
    }


def credibility_for_graph(
    graph: ClaimGraph, *, today: date | None = None
) -> dict[str, CredibilityFeatures]:
    """Score every source in the graph, including graph-derived corroboration."""
    corroboration = corroboration_scores(graph)
    return {
        source.source_id: explain_source(
            source,
            corroboration=corroboration.get(source.source_id, 0.5),
            today=today,
        )
        for source in graph.sources
    }


__all__ = [
    "CITATION_SATURATION",
    "FEATURE_WEIGHTS",
    "HIGH_RIGOR_VENUE_MARKERS",
    "RECENCY_HALF_LIFE_YEARS",
    "SOURCE_TYPE_PRIOR",
    "BeliefResult",
    "CredibilityFeatures",
    "aggregate_belief",
    "aggregate_graph",
    "corroboration_scores",
    "credibility_for_graph",
    "explain_source",
    "score_source",
]
