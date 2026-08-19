"""Build `artifacts/fixtures/mini_graph.json` — a 50-node subset for Phase 2.

Phase 2 should be able to develop and test without a corpus, a FAISS index, or a
pipeline run. The subset is chosen to be *representative rather than convenient*:
picking the first 50 nodes would hand Phase 2 a fixture of singletons with no
multi-source agreement and no qualifier variety, and Phase 2 would then discover
every interesting case only in production.

Selection priority:
  1. multi-source nodes  — the only ones that can show cross-source agreement
  2. nodes with qualifiers — needed to exercise scope-mismatch logic
  3. multi-member nodes  — non-trivial clusters
  4. a deterministic sample of the rest, for shape
"""

from typing import Any

from veritas.config import Settings
from veritas.contracts import CONTRACT_VERSION, ClaimGraph, assert_valid_handoff, write_graph
from veritas.logging import get_logger
from veritas.store import CorpusStore

log = get_logger(__name__)

FIXTURE_NODES = 50


def _selection_key(node: Any) -> tuple[int, int, int, str]:
    """Sort key: most interesting first, ties broken deterministically by id."""
    return (
        -len(node.source_ids),
        -len(node.qualifiers),
        -len(node.member_raw_claim_ids),
        node.node_id,
    )


def build_mini_graph(
    store: CorpusStore, settings: Settings, *, limit: int = FIXTURE_NODES
) -> ClaimGraph:
    nodes = sorted(store.iter_claim_nodes(), key=_selection_key)[:limit]
    if not nodes:
        raise RuntimeError("no claim nodes; run `veritas canonicalize` first")

    # Sorted for a stable, diff-friendly file.
    nodes = sorted(nodes, key=lambda n: n.node_id)
    cited = {sid for node in nodes for sid in node.source_ids}
    sources = [s for s in store.iter_sources() if s.source_id in cited]

    multi_source = sum(1 for n in nodes if len(n.source_ids) > 1)
    with_qualifiers = sum(1 for n in nodes if n.qualifiers)

    graph = ClaimGraph(
        contract_version=CONTRACT_VERSION,
        nodes=nodes,
        edges=[],
        sources=sources,
        build_metadata={
            "fixture": True,
            "purpose": (
                "50-node subset so Phase 2 can develop and test without running "
                "the pipeline. Nodes are selected for coverage (multi-source, "
                "qualifier-bearing, multi-member first), not at random."
            ),
            "config_hash": settings.config_hash,
            "counts": {
                "nodes": len(nodes),
                "sources": len(sources),
                "edges": 0,
                "multi_source_nodes": multi_source,
                "nodes_with_qualifiers": with_qualifiers,
            },
            "phase": 1,
        },
    )
    assert_valid_handoff(graph)
    return graph


def write_mini_graph(store: CorpusStore, settings: Settings) -> dict[str, Any]:
    graph = build_mini_graph(store, settings)
    path = settings.artifacts_dir / "fixtures" / "mini_graph.json"
    write_graph(graph, path)
    log.info("wrote fixture %s", path)
    return {
        "path": str(path),
        "nodes": len(graph.nodes),
        "sources": len(graph.sources),
        "multi_source_nodes": graph.build_metadata["counts"]["multi_source_nodes"],
        "nodes_with_qualifiers": graph.build_metadata["counts"]["nodes_with_qualifiers"],
        "bytes": path.stat().st_size,
    }


__all__ = ["FIXTURE_NODES", "build_mini_graph", "write_mini_graph"]
