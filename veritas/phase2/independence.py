"""Source independence: which sources are actually separate pieces of evidence.

The failure this prevents is the one that makes naive aggregation useless. Five
news outlets reporting the same trial look like five confirmations to any system
that counts sources. They are one. A belief score that treats syndicated
coverage as independent replication will report high confidence in whatever got
the most press, which is close to the opposite of what a research agent is for.

Sources are grouped into correlation clusters; aggregation counts each cluster
once. Three signals, all cheap and all inspectable:

  same_publisher   the same outlet publishing twice is not two witnesses
  shared_doi       news articles citing the same DOI are downstream of one study
  near_duplicate   near-identical titles are syndication

Deliberately conservative: a wrong merge silently destroys real corroborating
evidence, while a missed merge only leaves the old over-counting in place. When
in doubt, sources stay independent — and the joins are reported so the call can
be audited.

MEASURED ON THIS CORPUS (364 sources): zero correlation clusters,
over_count_factor 1.0. That number is honest but weak, and it should not be read
as "correlated sources handled". Two of the three signals cannot fire here at
all: Phase 1 leaves `Source.publisher` unset on all 364 records, and no field
records "this article is about that paper", so `same_publisher` and `shared_doi`
are structurally dead. The third signal ran and correctly found nothing — all
362 DOIs are distinct and the highest title Jaccard in the corpus is 0.632.

Worse, the corpus's real correlation structure is one none of the three signals
models. The closest title pair is two separate papers both reporting post hoc
analyses of the *same trial* (MAVIDOS) — different DOIs, different outcomes,
one cohort. They are not independent evidence, and this module counts them
twice. Detecting that needs trial-registration or cohort identifiers that Phase 1
does not extract, so it is a known gap rather than a solved problem: on a corpus
of clinical literature, shared-cohort is probably the dominant form of
correlation, and syndication — the case this module handles — is the rare one.
"""

import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

from veritas.contracts import ClaimGraph, Source
from veritas.logging import get_logger

log = get_logger(__name__)

TITLE_SIMILARITY_THRESHOLD = 0.85
_WORD = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
    "has", "have", "in", "is", "it", "its", "of", "on", "or", "that",
    "the", "to", "was", "were", "with",
})


@dataclass(frozen=True)
class CorrelationCluster:
    """A set of sources that count as one piece of evidence, and why."""

    cluster_id: str
    source_ids: tuple[str, ...]
    reason: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "cluster_id": self.cluster_id,
            "source_ids": list(self.source_ids),
            "reason": self.reason,
            "size": len(self.source_ids),
        }


def _title_tokens(title: str) -> frozenset[str]:
    return frozenset(w for w in _WORD.findall(title.lower()) if w not in _STOPWORDS)


def _jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _shared_doi(source: Source) -> str | None:
    """The DOI this source is *about*, when it is reporting on something else.

    A news article carrying `references_doi` is downstream of that paper; the
    paper itself is the primary source and keeps its own identity.
    """
    if source.source_type in ("peer_reviewed", "preprint"):
        return None
    doi = source.metadata.get("references_doi") or source.metadata.get("cites_doi")
    return str(doi).lower().strip() if doi else None


def build_correlation_clusters(sources: list[Source]) -> list[CorrelationCluster]:
    """Group sources into correlation clusters.

    Union-find is correct here, unlike in Phase 1's claim clustering: correlation
    genuinely is transitive. If A and B are the same outlet and B and C cite the
    same DOI, all three trace back to one origin. Claim equivalence is not
    transitive in that way, which is why Phase 1 uses complete linkage instead.
    """
    parent: dict[str, str] = {s.source_id: s.source_id for s in sources}
    reasons: dict[str, set[str]] = defaultdict(set)

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str, reason: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
        reasons[min(find(a), find(b))].add(reason)

    by_publisher: dict[str, list[str]] = defaultdict(list)
    by_doi: dict[str, list[str]] = defaultdict(list)
    for source in sources:
        # Primary literature is never merged by publisher: two trials in The
        # Lancet are two trials. Only non-primary outlets syndicate.
        if source.publisher and source.source_type not in ("peer_reviewed", "preprint"):
            by_publisher[source.publisher.lower().strip()].append(source.source_id)
        doi = _shared_doi(source)
        if doi:
            by_doi[doi].append(source.source_id)

    for group in by_publisher.values():
        for other in group[1:]:
            union(group[0], other, "same_publisher")
    for group in by_doi.values():
        for other in group[1:]:
            union(group[0], other, "shared_doi")

    # Near-duplicate titles catch syndication across outlets, which the two
    # signals above miss. O(n^2), but n is source count, not pair count.
    titled = [(s.source_id, _title_tokens(s.title)) for s in sources if s.title]
    for i, (id_a, tokens_a) in enumerate(titled):
        for id_b, tokens_b in titled[i + 1 :]:
            if _jaccard(tokens_a, tokens_b) >= TITLE_SIMILARITY_THRESHOLD:
                union(id_a, id_b, "near_duplicate_title")

    members: dict[str, list[str]] = defaultdict(list)
    for source in sources:
        members[find(source.source_id)].append(source.source_id)

    clusters = [
        CorrelationCluster(
            cluster_id=root,
            source_ids=tuple(sorted(ids)),
            reason=", ".join(sorted(reasons.get(root, {"singleton"}))),
        )
        for root, ids in sorted(members.items())
    ]
    merged = sum(1 for c in clusters if len(c.source_ids) > 1)
    log.info(
        "independence: %d sources -> %d clusters (%d non-singleton)",
        len(sources),
        len(clusters),
        merged,
    )
    return clusters


def independence_map(sources: list[Source]) -> dict[str, str]:
    """source_id -> correlation-cluster id, for `aggregate_belief`."""
    return {
        source_id: cluster.cluster_id
        for cluster in build_correlation_clusters(sources)
        for source_id in cluster.source_ids
    }


def independence_report(graph: ClaimGraph) -> dict[str, Any]:
    """Summary of the correlation structure, for the ablation table."""
    clusters = build_correlation_clusters(list(graph.sources))
    non_singleton = [c for c in clusters if len(c.source_ids) > 1]
    by_reason: dict[str, int] = defaultdict(int)
    for cluster in non_singleton:
        by_reason[cluster.reason] += 1
    return {
        "sources": len(graph.sources),
        "clusters": len(clusters),
        "non_singleton_clusters": len(non_singleton),
        "sources_in_non_singleton_clusters": sum(len(c.source_ids) for c in non_singleton),
        "largest_cluster": max((len(c.source_ids) for c in clusters), default=0),
        "effective_source_count": len(clusters),
        "over_count_factor": round(len(graph.sources) / max(1, len(clusters)), 4),
        "clusters_by_reason": dict(sorted(by_reason.items())),
        "examples": [
            c.as_dict()
            for c in sorted(non_singleton, key=lambda c: -len(c.source_ids))[:10]
        ],
    }


__all__ = [
    "TITLE_SIMILARITY_THRESHOLD",
    "CorrelationCluster",
    "build_correlation_clusters",
    "independence_map",
    "independence_report",
]
