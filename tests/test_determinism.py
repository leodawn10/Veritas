"""Byte-identical serialization.

`graph.json` is the handoff artifact; if two runs over the same corpus produce
different bytes, no diff is trustworthy and no metric is reproducible.
"""

from datetime import date

import pytest

from veritas.contracts import (
    CONTRACT_VERSION,
    ClaimGraph,
    ClaimNode,
    Source,
    graph_to_json,
    node_id,
    read_graph,
    source_id,
    write_graph,
)

# These are the handoff invariants Phase 2 runs first via `make verify-handoff`.
pytestmark = pytest.mark.contract


def _source(uri: str, title: str) -> Source:
    return Source(
        source_id=source_id(uri),
        uri=uri,
        title=title,
        publisher="P",
        published_at=date(2024, 1, 1),
        source_type="preprint",
        metadata={"zeta": 1, "alpha": 2},
    )


def _node(members: list[str], sources: list[str]) -> ClaimNode:
    return ClaimNode(
        node_id=node_id(members),
        canonical_text="A claim.",
        member_raw_claim_ids=members,
        source_ids=sources,
        claim_type="quantitative",
        qualifiers={"z": 1, "a": 2},
        cluster_confidence=0.5,
    )


def _graph(reverse: bool = False) -> ClaimGraph:
    sources = [_source("https://a.example", "A"), _source("https://b.example", "B")]
    nodes = [
        _node(["rc_1", "rc_2"], [sources[0].source_id]),
        _node(["rc_3"], [sources[1].source_id]),
    ]
    if reverse:
        sources = list(reversed(sources))
        nodes = list(reversed(nodes))
    return ClaimGraph(
        contract_version=CONTRACT_VERSION,
        nodes=nodes,
        edges=[],
        sources=sources,
        build_metadata={"config_hash": "deadbeef", "counts": {"nodes": 2}},
    )


def test_serialization_is_stable_across_calls():
    graph = _graph()
    assert graph_to_json(graph) == graph_to_json(graph)


def test_collection_order_does_not_affect_bytes():
    # Two runs that discover the same nodes in a different order must not
    # produce a diff.
    assert graph_to_json(_graph()) == graph_to_json(_graph(reverse=True))


def test_dict_key_order_does_not_affect_bytes():
    a = _graph().model_copy(update={"build_metadata": {"x": 1, "y": 2}})
    b = _graph().model_copy(update={"build_metadata": {"y": 2, "x": 1}})
    assert graph_to_json(a) == graph_to_json(b)


def test_roundtrip_through_disk_preserves_bytes(tmp_path):
    path = write_graph(_graph(), tmp_path / "graph.json")
    reloaded = read_graph(path)
    assert graph_to_json(reloaded) == graph_to_json(_graph())


def test_output_ends_with_a_single_newline():
    text = graph_to_json(_graph())
    assert text.endswith("}\n")
    assert not text.endswith("\n\n")


def test_non_ascii_text_is_not_escaped():
    graph = _graph().model_copy(update={"build_metadata": {"note": "effect size ±0.3 µg/dL"}})
    assert "±0.3 µg/dL" in graph_to_json(graph)
