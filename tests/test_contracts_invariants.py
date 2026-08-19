"""Tests for the invariant checkers that `make verify-handoff` runs."""

import pytest

from tests.test_contracts_schema import DOC_TEXT, make_node, make_source
from veritas.contracts import (
    CONTRACT_VERSION,
    ClaimEdge,
    ClaimGraph,
    ContractViolation,
    EvidenceSpan,
    assert_valid_handoff,
    check_graph,
    check_span_roundtrip,
    check_spans,
    node_id,
)
from veritas.contracts.invariants import check_nodes

# These are the handoff invariants Phase 2 runs first via `make verify-handoff`.
pytestmark = pytest.mark.contract


class TestSpanRoundtrip:
    def test_matching_span_passes(self):
        span = EvidenceSpan(doc_id="doc_1", start_char=0, end_char=10, text=DOC_TEXT[0:10])
        assert check_span_roundtrip(span, DOC_TEXT) == []

    def test_offset_drift_is_caught(self):
        # Same text, wrong offsets: constructing it is legal (the width matches),
        # so only the round-trip against the document catches it.
        span = EvidenceSpan(doc_id="doc_1", start_char=5, end_char=15, text=DOC_TEXT[0:10])
        violations = check_span_roundtrip(span, DOC_TEXT)
        assert len(violations) == 1
        assert "round-trip failed" in violations[0]

    def test_span_past_end_of_document_is_caught(self):
        span = EvidenceSpan(doc_id="doc_1", start_char=0, end_char=10, text="0123456789")
        violations = check_span_roundtrip(span, "short")
        assert "exceeds document length" in violations[0]

    def test_check_spans_reports_unknown_document(self):
        span = EvidenceSpan(doc_id="doc_missing", start_char=0, end_char=4, text="abcd")

        def lookup(doc_id: str) -> str:
            raise KeyError(doc_id)

        violations = check_spans([span], lookup)
        assert "unknown doc_id" in violations[0]

    def test_check_spans_reports_every_failure_not_just_the_first(self):
        spans = [
            EvidenceSpan(doc_id="doc_1", start_char=5, end_char=15, text=DOC_TEXT[0:10]),
            EvidenceSpan(doc_id="doc_1", start_char=6, end_char=16, text=DOC_TEXT[0:10]),
        ]
        assert len(check_spans(spans, lambda _: DOC_TEXT)) == 2


class TestGraphInvariants:
    def _graph(self, **overrides) -> ClaimGraph:
        source = make_source()
        node = make_node(source_ids=[source.source_id])
        base = {
            "contract_version": CONTRACT_VERSION,
            "nodes": [node],
            "edges": [],
            "sources": [source],
        }
        return ClaimGraph(**{**base, **overrides})

    def test_valid_phase1_graph_passes(self):
        assert check_graph(self._graph()) == []
        assert_valid_handoff(self._graph())

    def test_version_mismatch_is_reported(self):
        graph = self._graph(contract_version="0.9.0")
        assert any("contract_version mismatch" in v for v in check_graph(graph))

    def test_node_referencing_unknown_source_is_reported(self):
        source = make_source()
        orphan = make_node(source_ids=["src_nowhere"])
        graph = ClaimGraph(contract_version=CONTRACT_VERSION, nodes=[orphan], sources=[source])
        assert any("unknown source" in v for v in check_graph(graph))

    def test_node_id_drift_from_membership_is_reported(self):
        # A node whose ID no longer matches its members means identity and
        # content have diverged — the cluster was edited without re-keying.
        drifted = make_node().model_copy(update={"node_id": "node_handwritten"})
        graph = ClaimGraph(
            contract_version=CONTRACT_VERSION,
            nodes=[drifted],
            sources=[make_source()],
        )
        assert any("does not match the ID derived" in v for v in check_nodes(graph))

    def test_raw_claim_in_two_nodes_is_reported(self):
        source = make_source()
        a = make_node(members=["rc_1", "rc_2"], source_ids=[source.source_id])
        b = make_node(members=["rc_2", "rc_3"], source_ids=[source.source_id])
        graph = ClaimGraph(contract_version=CONTRACT_VERSION, nodes=[a, b], sources=[source])
        assert any("belongs to two nodes" in v for v in check_nodes(graph))

    def test_phase1_must_emit_no_edges(self):
        node = make_node()
        edge = ClaimEdge(
            edge_id="edge_1",
            src_node_id=node.node_id,
            dst_node_id=node.node_id,
            relation="neutral",
            confidence=0.5,
        )
        graph = self._graph(nodes=[node], edges=[edge])
        assert any("must emit zero edges" in v for v in check_graph(graph))
        # Phase 2 runs the same checks with the Phase 1 rule switched off.
        assert not any("must emit zero edges" in v for v in check_graph(graph, expect_phase1=False))

    def test_dangling_edge_endpoint_is_reported(self):
        node = make_node()
        edge = ClaimEdge(
            edge_id="edge_1",
            src_node_id=node.node_id,
            dst_node_id="node_missing",
            relation="supports",
            confidence=0.5,
        )
        graph = self._graph(nodes=[node], edges=[edge])
        violations = check_graph(graph, expect_phase1=False)
        assert any("dangling dst_node_id" in v for v in violations)

    def test_assert_valid_handoff_lists_every_violation(self):
        graph = self._graph(contract_version="0.0.1", nodes=[make_node(source_ids=["nope"])])
        with pytest.raises(ContractViolation) as excinfo:
            assert_valid_handoff(graph)
        message = str(excinfo.value)
        assert "contract_version mismatch" in message
        assert "unknown source" in message


class TestNodeIdMembershipCoupling:
    def test_same_members_in_any_order_give_the_same_id(self):
        assert node_id(["rc_b", "rc_a"]) == node_id(["rc_a", "rc_b", "rc_a"])

    def test_different_members_give_different_ids(self):
        assert node_id(["rc_a"]) != node_id(["rc_b"])

    def test_empty_membership_is_rejected(self):
        with pytest.raises(ValueError, match="at least one member"):
            node_id([])
