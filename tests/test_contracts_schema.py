"""Schema-level tests for the frozen contract.

These encode the promises Phase 2 is allowed to rely on. A change that breaks
one of these is a contract-version bump, not a bugfix.
"""

from datetime import UTC, date, datetime

import pytest
from pydantic import ValidationError

from veritas.contracts import (
    CONTRACT_VERSION,
    Chunk,
    ClaimEdge,
    ClaimGraph,
    ClaimNode,
    Document,
    EvidenceSpan,
    RawClaim,
    Source,
    node_id,
    source_id,
)

# These are the handoff invariants Phase 2 runs first via `make verify-handoff`.
pytestmark = pytest.mark.contract

DOC_TEXT = "Vitamin D reduces fracture risk by 10% in adults over 65. Other trials disagree."


def make_source(**overrides) -> Source:
    base = {
        "source_id": source_id("https://example.org/trial"),
        "uri": "https://example.org/trial",
        "title": "A Trial",
        "publisher": "Journal of Things",
        "published_at": date(2024, 3, 1),
        "source_type": "peer_reviewed",
        "metadata": {"citations": 42},
    }
    return Source(**{**base, **overrides})


def make_span(**overrides) -> EvidenceSpan:
    base = {"doc_id": "doc_1", "start_char": 0, "end_char": 55, "text": DOC_TEXT[0:55]}
    return EvidenceSpan(**{**base, **overrides})


def make_raw_claim(**overrides) -> RawClaim:
    base = {
        "raw_claim_id": "rc_1",
        "doc_id": "doc_1",
        "source_id": "src_1",
        "text": "Vitamin D supplementation reduces fracture risk by 10% in adults over 65.",
        "evidence": [make_span()],
        "claim_type": "causal",
        "polarity": "affirm",
        "qualifiers": {"population": "adults over 65", "effect_size": "10%"},
        "extraction_confidence": 0.9,
    }
    return RawClaim(**{**base, **overrides})


def make_node(members: list[str] | None = None, **overrides) -> ClaimNode:
    members = members or ["rc_1", "rc_2"]
    base = {
        "node_id": node_id(members),
        "canonical_text": "Vitamin D reduces fracture risk by 10% in adults over 65.",
        "member_raw_claim_ids": members,
        "source_ids": ["src_1"],
        "claim_type": "causal",
        "qualifiers": {"population": "adults over 65"},
        "cluster_confidence": 0.8,
    }
    return ClaimNode(**{**base, **overrides})


class TestImmutabilityAndClosedness:
    def test_models_are_frozen(self):
        span = make_span()
        with pytest.raises(ValidationError):
            span.start_char = 5

    def test_unknown_fields_are_rejected(self):
        # Silent field drops are how a Phase 1 rename becomes a Phase 2 mystery.
        with pytest.raises(ValidationError):
            make_source(unexpected_field="boom")


class TestEvidenceSpan:
    def test_span_width_must_match_text_length(self):
        with pytest.raises(ValidationError, match="does not match span width"):
            EvidenceSpan(doc_id="doc_1", start_char=0, end_char=10, text="too short")

    def test_empty_span_is_rejected(self):
        with pytest.raises(ValidationError):
            EvidenceSpan(doc_id="doc_1", start_char=5, end_char=5, text="")

    def test_reversed_span_is_rejected(self):
        with pytest.raises(ValidationError, match="must be >"):
            EvidenceSpan(doc_id="doc_1", start_char=10, end_char=4, text="abcdef")

    def test_negative_offset_is_rejected(self):
        with pytest.raises(ValidationError):
            EvidenceSpan(doc_id="doc_1", start_char=-1, end_char=4, text="abcd")

    def test_roundtrip_against_real_document_text(self):
        span = make_span()
        assert DOC_TEXT[span.start_char : span.end_char] == span.text


class TestRawClaim:
    def test_evidence_is_required(self):
        with pytest.raises(ValidationError):
            make_raw_claim(evidence=[])

    def test_evidence_must_belong_to_the_claims_document(self):
        foreign = make_span(doc_id="doc_other")
        with pytest.raises(ValidationError, match="does not match claim doc_id"):
            make_raw_claim(evidence=[foreign])

    def test_confidence_is_bounded(self):
        with pytest.raises(ValidationError):
            make_raw_claim(extraction_confidence=1.4)

    def test_confidence_is_rounded_for_reproducibility(self):
        claim = make_raw_claim(extraction_confidence=0.123456789)
        assert claim.extraction_confidence == 0.123457

    def test_claim_type_vocabulary_is_closed(self):
        with pytest.raises(ValidationError):
            make_raw_claim(claim_type="speculative")


class TestClaimNode:
    def test_member_ids_are_deduplicated_and_sorted(self):
        node = make_node(members=["rc_9", "rc_1", "rc_9", "rc_5"])
        assert node.member_raw_claim_ids == ["rc_1", "rc_5", "rc_9"]

    def test_node_requires_at_least_one_member_and_source(self):
        with pytest.raises(ValidationError):
            make_node(member_raw_claim_ids=[])
        with pytest.raises(ValidationError):
            make_node(source_ids=[])

    def test_node_id_is_derivable_from_membership(self):
        node = make_node(members=["rc_b", "rc_a"])
        assert node.node_id == node_id(["rc_a", "rc_b"])


class TestClaimEdge:
    def test_edge_schema_exists_and_validates(self):
        edge = ClaimEdge(
            edge_id="edge_1",
            src_node_id="node_a",
            dst_node_id="node_b",
            relation="refutes",
            confidence=0.7,
            evidence=[],
            contradiction_type="numeric_disagreement",
            rationale="10% vs 40% risk reduction in the same population",
        )
        assert edge.relation == "refutes"

    def test_contradiction_type_requires_a_refutes_relation(self):
        with pytest.raises(ValidationError, match="only meaningful when relation"):
            ClaimEdge(
                edge_id="edge_2",
                src_node_id="node_a",
                dst_node_id="node_b",
                relation="supports",
                confidence=0.7,
                contradiction_type="direct_negation",
            )


class TestChunkAndDocument:
    def test_chunk_offsets_must_match_text(self):
        with pytest.raises(ValidationError, match="does not match span width"):
            Chunk(
                chunk_id="chk_1",
                doc_id="doc_1",
                text="abc",
                start_char=0,
                end_char=99,
                embedding_id=0,
            )

    def test_document_requires_timezone_aware_timestamp(self):
        with pytest.raises(ValidationError, match="timezone-aware"):
            Document(
                doc_id="doc_1",
                source_id="src_1",
                text=DOC_TEXT,
                ingested_at=datetime(2026, 8, 10, 12, 0, 0),
            )

    def test_document_text_is_never_whitespace_stripped(self):
        raw = "  leading and trailing whitespace is part of the offsets  "
        doc = Document(
            doc_id="doc_1",
            source_id="src_1",
            text=raw,
            ingested_at=datetime(2026, 8, 10, 12, 0, tzinfo=UTC),
        )
        assert doc.text == raw


class TestClaimGraph:
    def test_phase1_graph_shape(self):
        graph = ClaimGraph(
            contract_version=CONTRACT_VERSION,
            nodes=[make_node()],
            edges=[],
            sources=[make_source()],
            build_metadata={"config_hash": "abc123"},
        )
        assert graph.edges == []
        assert len(graph.nodes) == 1

    def test_indexes_resolve_by_id(self):
        source = make_source()
        node = make_node()
        graph = ClaimGraph(contract_version=CONTRACT_VERSION, nodes=[node], sources=[source])
        assert graph.node_index()[node.node_id] is node
        assert graph.source_index()[source.source_id] is source
