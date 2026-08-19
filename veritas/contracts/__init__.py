"""VERITAS Phase 1 -> Phase 2 contract.

A standalone, importable module with no dependency on the rest of the codebase
(stdlib + pydantic only). Phase 2 should import from here and nowhere else in
`veritas`.

    from veritas.contracts import ClaimGraph, CONTRACT_VERSION, read_graph

Contents:
    models          Source, Document, Chunk, EvidenceSpan, RawClaim,
                    ClaimNode, ClaimEdge, ClaimGraph
    enums           the closed vocabularies, as Literal aliases + runtime tuples
    ids             deterministic, content-derived identifier construction
    services        RetrievalService, the Protocol Phase 2 calls
    serialization   canonical byte-identical JSON
    invariants      executable invariant checks (`make verify-handoff`)
"""

from veritas.contracts.enums import (
    CLAIM_TYPES,
    CONTRADICTION_TYPES,
    POLARITIES,
    RELATIONS,
    SOURCE_TYPES,
    ClaimType,
    ContradictionType,
    Polarity,
    Relation,
    SourceType,
)
from veritas.contracts.ids import (
    chunk_id,
    content_digest,
    document_id,
    edge_id,
    node_id,
    raw_claim_id,
    source_id,
    stable_id,
)
from veritas.contracts.invariants import (
    ContractViolation,
    assert_valid_handoff,
    check_graph,
    check_span_roundtrip,
    check_spans,
)
from veritas.contracts.models import (
    Chunk,
    ClaimEdge,
    ClaimGraph,
    ClaimNode,
    Confidence,
    ContractModel,
    Document,
    EvidenceSpan,
    RawClaim,
    Source,
)
from veritas.contracts.serialization import (
    canonicalize_graph,
    graph_to_json,
    read_graph,
    write_graph,
)
from veritas.contracts.services import RetrievalService
from veritas.contracts.version import CONTRACT_VERSION

__all__ = [
    "CLAIM_TYPES",
    "CONTRACT_VERSION",
    "CONTRADICTION_TYPES",
    "POLARITIES",
    "RELATIONS",
    "SOURCE_TYPES",
    "Chunk",
    "ClaimEdge",
    "ClaimGraph",
    "ClaimNode",
    "ClaimType",
    "Confidence",
    "ContractModel",
    "ContractViolation",
    "ContradictionType",
    "Document",
    "EvidenceSpan",
    "Polarity",
    "RawClaim",
    "Relation",
    "RetrievalService",
    "Source",
    "SourceType",
    "assert_valid_handoff",
    "canonicalize_graph",
    "check_graph",
    "check_span_roundtrip",
    "check_spans",
    "chunk_id",
    "content_digest",
    "document_id",
    "edge_id",
    "graph_to_json",
    "node_id",
    "raw_claim_id",
    "read_graph",
    "source_id",
    "stable_id",
    "write_graph",
]
