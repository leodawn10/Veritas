"""Executable statements of every contract invariant.

These are pure functions over contract objects with no dependency on storage, so
Phase 2 can run them against a graph it loaded from anywhere. `make verify-handoff`
is a thin wrapper around `check_graph` plus the span round-trip check.

Each checker returns a list of human-readable violations rather than raising on
the first one — a handoff report that names all 14 broken spans is more useful
than one that names the first.
"""

from collections.abc import Callable, Iterable

from veritas.contracts.ids import node_id as recompute_node_id
from veritas.contracts.models import ClaimGraph, EvidenceSpan
from veritas.contracts.version import CONTRACT_VERSION


class ContractViolation(AssertionError):
    """Raised by `assert_valid_handoff` when any invariant fails."""


def check_span_roundtrip(span: EvidenceSpan, document_text: str) -> list[str]:
    """THE invariant: `document_text[start:end]` must equal `span.text`, exactly.

    Downstream verification is impossible without this — Phase 2 quoting evidence
    at a user is only honest if the offsets really point at that text.
    """
    if span.end_char > len(document_text):
        return [
            f"span {span.doc_id}[{span.start_char}:{span.end_char}] exceeds document "
            f"length {len(document_text)}"
        ]
    actual = document_text[span.start_char : span.end_char]
    if actual != span.text:
        return [
            f"span {span.doc_id}[{span.start_char}:{span.end_char}] round-trip failed: "
            f"document has {actual!r}, span claims {span.text!r}"
        ]
    return []


def check_schema_version(graph: ClaimGraph, expected: str = CONTRACT_VERSION) -> list[str]:
    """The graph was written against the contract version this code implements."""
    if graph.contract_version != expected:
        return [
            f"contract_version mismatch: graph says {graph.contract_version!r}, "
            f"this build implements {expected!r}"
        ]
    return []


def check_nodes(graph: ClaimGraph) -> list[str]:
    """Every node has members, has at least one known source, and owns a derived ID."""
    violations: list[str] = []
    known_sources = set(graph.source_index())
    seen_node_ids: set[str] = set()
    seen_members: dict[str, str] = {}

    for node in graph.nodes:
        if node.node_id in seen_node_ids:
            violations.append(f"duplicate node_id {node.node_id!r}")
        seen_node_ids.add(node.node_id)

        if not node.member_raw_claim_ids:
            violations.append(f"node {node.node_id!r} has no member raw claims")
        if not node.source_ids:
            violations.append(f"node {node.node_id!r} has no source_ids")

        for source_id in node.source_ids:
            if source_id not in known_sources:
                violations.append(
                    f"node {node.node_id!r} references unknown source {source_id!r}"
                )

        expected_id = recompute_node_id(node.member_raw_claim_ids)
        if node.node_id != expected_id:
            violations.append(
                f"node {node.node_id!r} does not match the ID derived from its "
                f"members ({expected_id!r}) — membership and identity have drifted"
            )

        for member in node.member_raw_claim_ids:
            if member in seen_members and seen_members[member] != node.node_id:
                violations.append(
                    f"raw claim {member!r} belongs to two nodes: "
                    f"{seen_members[member]!r} and {node.node_id!r}"
                )
            seen_members[member] = node.node_id

    return violations


def check_edges(graph: ClaimGraph) -> list[str]:
    """Edges resolve to real nodes. (Phase 1 emits none; this guards Phase 2.)"""
    violations: list[str] = []
    known_nodes = set(graph.node_index())
    seen_edge_ids: set[str] = set()

    for edge in graph.edges:
        if edge.edge_id in seen_edge_ids:
            violations.append(f"duplicate edge_id {edge.edge_id!r}")
        seen_edge_ids.add(edge.edge_id)

        for endpoint, label in ((edge.src_node_id, "src"), (edge.dst_node_id, "dst")):
            if endpoint not in known_nodes:
                violations.append(
                    f"edge {edge.edge_id!r} has dangling {label}_node_id {endpoint!r}"
                )
    return violations


def check_phase1_edges_empty(graph: ClaimGraph) -> list[str]:
    """Phase 1's own scope check: the nodes ship, the edges do not."""
    if graph.edges:
        return [
            f"Phase 1 must emit zero edges, found {len(graph.edges)} — "
            f"relation classification is Phase 2's job"
        ]
    return []


def check_graph(graph: ClaimGraph, *, expect_phase1: bool = True) -> list[str]:
    """Run every storage-independent invariant. Returns all violations found."""
    violations = [
        *check_schema_version(graph),
        *check_nodes(graph),
        *check_edges(graph),
    ]
    if expect_phase1:
        violations.extend(check_phase1_edges_empty(graph))
    return violations


def check_spans(
    spans: Iterable[EvidenceSpan], get_document_text: Callable[[str], str]
) -> list[str]:
    """Round-trip every span against its document. `get_document_text` maps doc_id -> text."""
    violations: list[str] = []
    for span in spans:
        try:
            text = get_document_text(span.doc_id)
        except KeyError:
            violations.append(f"span references unknown doc_id {span.doc_id!r}")
            continue
        violations.extend(check_span_roundtrip(span, text))
    return violations


def assert_valid_handoff(graph: ClaimGraph, *, expect_phase1: bool = True) -> None:
    """Raise `ContractViolation` listing every problem, or return cleanly."""
    violations = check_graph(graph, expect_phase1=expect_phase1)
    if violations:
        listed = "\n  - ".join(violations)
        raise ContractViolation(
            f"{len(violations)} contract violation(s):\n  - {listed}"
        )


__all__ = [
    "ContractViolation",
    "assert_valid_handoff",
    "check_edges",
    "check_graph",
    "check_nodes",
    "check_phase1_edges_empty",
    "check_schema_version",
    "check_span_roundtrip",
    "check_spans",
]
