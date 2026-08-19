"""Two-stage canonicalization: embedding blocking, then pairwise equivalence.

Stage 1 (blocking) keeps the problem tractable — an all-pairs comparison over
~2,000 claims is 2M decisions, and over a realistic corpus it is far worse.
Exact NumPy kNN reduces each claim to a handful of plausible partners; see
`veritas.canonicalize.blocking` for why FAISS is not used at this step.

Stage 2 (clustering) uses **complete linkage**: a claim joins a cluster only if
it is equivalent to *every* member already in it. Single-linkage / union-find
would be simpler, but it merges transitively — A~B and B~C drags A and C together
even when A and C conflict outright. That is precisely how a 10% claim and a 40%
claim end up in the same node, so the more expensive linkage is the correct one
here.
"""

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from veritas.canonicalize.blocking import knn
from veritas.canonicalize.equivalence import decide
from veritas.contracts import ClaimNode, RawClaim, node_id
from veritas.logging import get_logger

log = get_logger(__name__)


@dataclass
class ClusterReport:
    raw_claims: int
    nodes: int
    singleton_nodes: int
    multi_source_nodes: int
    largest_cluster: int
    mean_cluster_size: float
    candidate_pairs_considered: int
    merges_accepted: int
    merges_blocked: dict[str, int] = field(default_factory=dict)


def _canonical_text(members: list[RawClaim]) -> str:
    """Pick the cluster's representative phrasing.

    The most *specific* claim wins: the longest text among the members that
    carry the most qualifiers. A shorter, vaguer paraphrase would silently drop
    scope information that Phase 2 needs.
    """
    best_qualifier_count = max(len(m.qualifiers) for m in members)
    richest = [m for m in members if len(m.qualifiers) == best_qualifier_count]
    return max(richest, key=lambda m: (len(m.text), m.raw_claim_id)).text


def _merged_qualifiers(members: list[RawClaim]) -> dict[str, object]:
    """Union of member qualifiers.

    Members cannot hold conflicting values for the same key — the equivalence
    gate rejected exactly that — so a plain union is safe. Ties are broken by
    the longest (most specific) value for determinism.
    """
    merged: dict[str, object] = {}
    for member in sorted(members, key=lambda m: m.raw_claim_id):
        for key, value in member.qualifiers.items():
            if not value:
                continue
            current = merged.get(key)
            if current is None or len(str(value)) > len(str(current)):
                merged[key] = value
    return merged


def cluster_claims(
    claims: list[RawClaim],
    embeddings: np.ndarray[Any, Any],
    *,
    blocking_k: int,
    blocking_min_similarity: float,
    equivalence_threshold: float,
) -> tuple[list[ClaimNode], ClusterReport, dict[str, int]]:
    """Cluster claims into nodes. Returns nodes, a report, and node embedding rows."""
    if len(claims) != embeddings.shape[0]:
        raise ValueError("claims and embeddings must be the same length")

    # Exact NumPy kNN rather than FAISS — see veritas/canonicalize/blocking.py
    # for why a FAISS batch search cannot be used in a process that also loads
    # PyTorch on this platform.
    similarities, indices = knn(embeddings, blocking_k)

    # Deterministic processing order: claims are sorted by id, so the same
    # corpus always produces the same clusters.
    order = sorted(range(len(claims)), key=lambda i: claims[i].raw_claim_id)

    assigned: dict[int, int] = {}
    clusters: list[list[int]] = []
    blocked: dict[str, int] = {}
    considered = 0
    accepted = 0

    for position in order:
        claim = claims[position]
        # Candidate clusters are those containing a blocked neighbour.
        candidate_clusters: dict[int, float] = {}
        for neighbour, similarity in zip(
            indices[position], similarities[position], strict=True
        ):
            neighbour = int(neighbour)
            if neighbour < 0 or neighbour == position:
                continue
            if float(similarity) < blocking_min_similarity:
                continue
            cluster_index = assigned.get(neighbour)
            if cluster_index is None:
                continue
            candidate_clusters[cluster_index] = max(
                candidate_clusters.get(cluster_index, 0.0), float(similarity)
            )

        placed = False
        # Try the most similar cluster first.
        for cluster_index, _ in sorted(
            candidate_clusters.items(), key=lambda kv: (-kv[1], kv[0])
        ):
            cluster_members = clusters[cluster_index]
            fits = True
            for member_position in cluster_members:
                considered += 1
                similarity = float(
                    np.dot(embeddings[position], embeddings[member_position])
                )
                decision = decide(
                    claim,
                    claims[member_position],
                    similarity,
                    threshold=equivalence_threshold,
                )
                if not decision.equivalent:
                    blocked[decision.reason] = blocked.get(decision.reason, 0) + 1
                    fits = False
                    break
            if fits:
                cluster_members.append(position)
                assigned[position] = cluster_index
                accepted += 1
                placed = True
                break

        if not placed:
            clusters.append([position])
            assigned[position] = len(clusters) - 1

    nodes: list[ClaimNode] = []
    embedding_rows: dict[str, int] = {}
    for row, member_positions in enumerate(
        sorted(clusters, key=lambda c: min(claims[i].raw_claim_id for i in c))
    ):
        member_claims = [claims[i] for i in member_positions]
        member_ids = [m.raw_claim_id for m in member_claims]
        identifier = node_id(member_ids)
        nodes.append(
            ClaimNode(
                node_id=identifier,
                canonical_text=_canonical_text(member_claims),
                member_raw_claim_ids=member_ids,
                source_ids=sorted({m.source_id for m in member_claims}),
                claim_type=member_claims[0].claim_type,
                qualifiers=_merged_qualifiers(member_claims),
                cluster_confidence=round(
                    sum(m.extraction_confidence for m in member_claims) / len(member_claims), 6
                ),
            )
        )
        embedding_rows[identifier] = row

    sizes = [len(n.member_raw_claim_ids) for n in nodes] or [0]
    report = ClusterReport(
        raw_claims=len(claims),
        nodes=len(nodes),
        singleton_nodes=sum(1 for s in sizes if s == 1),
        multi_source_nodes=sum(1 for n in nodes if len(n.source_ids) > 1),
        largest_cluster=max(sizes),
        mean_cluster_size=round(sum(sizes) / len(sizes), 3),
        candidate_pairs_considered=considered,
        merges_accepted=accepted,
        merges_blocked=dict(sorted(blocked.items())),
    )
    return nodes, report, embedding_rows


__all__ = ["ClusterReport", "cluster_claims"]
