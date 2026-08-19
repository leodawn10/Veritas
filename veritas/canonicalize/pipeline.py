"""Canonicalization driver: embed claims, cluster, persist nodes + node index."""

from dataclasses import asdict
from typing import Any

import numpy as np

from veritas.canonicalize.cluster import cluster_claims
from veritas.config import Settings
from veritas.contracts import ClaimNode
from veritas.logging import get_logger
from veritas.retrieval.embeddings import Embedder, build_faiss_index
from veritas.retrieval.service import node_index_path
from veritas.store import CorpusStore

log = get_logger(__name__)


def _claim_embedding_text(text: str, qualifiers: dict[str, Any]) -> str:
    """What gets embedded for blocking.

    Qualifiers are appended so that two claims differing only in population land
    slightly further apart in the blocking stage. It is a weak signal — the hard
    gate in `equivalence.decide` is what actually prevents the merge — but it
    reduces the number of doomed candidate pairs the gate has to reject.
    """
    if not qualifiers:
        return text
    extras = " ".join(f"{k}={v}" for k, v in sorted(qualifiers.items()) if v)
    return f"{text} [{extras}]"


def canonicalize_corpus(store: CorpusStore, settings: Settings) -> dict[str, Any]:
    claims = list(store.iter_raw_claims())
    if not claims:
        raise RuntimeError("no raw claims found; run `veritas extract` first")

    embedder = Embedder(settings.embedding_model, seed=settings.seed)
    log.info("embedding %d claims for blocking", len(claims))
    vectors = embedder.encode_passages(
        [_claim_embedding_text(c.text, c.qualifiers) for c in claims]
    )

    nodes, report, embedding_rows = cluster_claims(
        claims,
        vectors,
        blocking_k=settings.blocking_k,
        blocking_min_similarity=settings.blocking_min_similarity,
        equivalence_threshold=settings.equivalence_threshold,
    )
    log.info("clustered %d claims into %d nodes", len(claims), len(nodes))

    store.add_claim_nodes(nodes, embedding_rows)
    _write_node_index(nodes, embedding_rows, embedder, settings)

    return {"clustering": asdict(report)}


def _write_node_index(
    nodes: list[ClaimNode],
    embedding_rows: dict[str, int],
    embedder: Embedder,
    settings: Settings,
) -> None:
    """Index node canonical texts so `neighbors_of_claim` can block for Phase 2."""
    ordered = sorted(nodes, key=lambda n: embedding_rows[n.node_id])
    vectors = embedder.encode_passages(
        [_claim_embedding_text(n.canonical_text, n.qualifiers) for n in ordered]
    )
    build_faiss_index(np.asarray(vectors, dtype="float32"), node_index_path(settings))


__all__ = ["canonicalize_corpus"]
