"""Assemble and write the handoff graph.

Nodes are populated; `edges` is empty by construction and asserted so before the
file is written. Emitting an edge here would mean Phase 1 had quietly started
doing relation classification.
"""

from typing import Any

from veritas.config import Settings
from veritas.contracts import (
    CONTRACT_VERSION,
    ClaimGraph,
    assert_valid_handoff,
    write_graph,
)
from veritas.logging import get_logger
from veritas.store import CorpusStore

log = get_logger(__name__)


def build_claim_graph(
    store: CorpusStore, settings: Settings, *, extra_metadata: dict[str, Any] | None = None
) -> ClaimGraph:
    nodes = list(store.iter_claim_nodes())
    if not nodes:
        raise RuntimeError("no claim nodes found; run `veritas canonicalize` first")

    # Only sources that actually back a node belong in the graph. Shipping all
    # 383 would imply every source contributed a claim, and would let a Phase 2
    # credibility average be computed over sources that never asserted anything.
    cited = {sid for node in nodes for sid in node.source_ids}
    sources = [s for s in store.iter_sources() if s.source_id in cited]

    counts = store.counts()
    # NOT a wall-clock build time. `datetime.now()` here silently broke the
    # byte-identical guarantee -- two builds of the same corpus produced
    # different SHA-256, which is exactly the drift this project claims not to
    # have. The corpus ingestion timestamp is deterministic for a fixed corpus
    # and answers the question the field was actually for: which snapshot of the
    # literature is this graph built from.
    ingested = [d.ingested_at for d in store.iter_documents()]
    corpus_ingested_at = max(ingested).isoformat() if ingested else None

    metadata: dict[str, Any] = {
        "config_hash": settings.config_hash,
        "corpus_ingested_at": corpus_ingested_at,
        "seed": settings.seed,
        "embedding_model": settings.embedding_model,
        "reranker_model": settings.reranker_model,
        "llm_model": settings.llm_model,
        "counts": {
            "documents": counts["documents"],
            "sources_in_corpus": counts["sources"],
            "sources_in_graph": len(sources),
            "chunks": counts["chunks"],
            "raw_claims": counts["raw_claims"],
            "evidence_spans": counts["evidence_spans"],
            "nodes": len(nodes),
            "edges": 0,
        },
        "thresholds": {
            "span_alignment_threshold": settings.span_alignment_threshold,
            "equivalence_threshold": settings.equivalence_threshold,
            "blocking_min_similarity": settings.blocking_min_similarity,
            "blocking_k": settings.blocking_k,
        },
        "phase": 1,
        "edges_are_empty_by_design": True,
    }
    if extra_metadata:
        metadata.update(extra_metadata)

    graph = ClaimGraph(
        contract_version=CONTRACT_VERSION,
        nodes=nodes,
        edges=[],
        sources=sources,
        build_metadata=metadata,
    )
    assert_valid_handoff(graph)
    return graph


def write_claim_graph(store: CorpusStore, settings: Settings, **kwargs: Any) -> dict[str, Any]:
    graph = build_claim_graph(store, settings, **kwargs)
    path = write_graph(graph, settings.graph_path)
    log.info("wrote %s (%d nodes, %d sources)", path, len(graph.nodes), len(graph.sources))
    return {
        "path": str(path),
        "nodes": len(graph.nodes),
        "edges": len(graph.edges),
        "sources": len(graph.sources),
        "contract_version": graph.contract_version,
        "bytes": path.stat().st_size,
    }


__all__ = ["build_claim_graph", "write_claim_graph"]
