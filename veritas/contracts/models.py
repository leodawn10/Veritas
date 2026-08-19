"""The frozen Phase 1 -> Phase 2 data contract.

Every model is immutable (`frozen=True`) and rejects unknown fields
(`extra="forbid"`). Immutability is what lets Phase 2 share node objects across
a graph traversal without defensive copying; `extra="forbid"` is what turns a
Phase 1 schema drift into a loud failure at load time rather than a silent
`None` three layers deep in Phase 2.

Two normalizations are applied at construction time, and they are part of the
contract because `graph.json` must be byte-identical across runs:

  * every confidence float is rounded to 6 decimal places, killing
    platform-dependent float noise from embedding and clustering math;
  * every list of IDs is deduplicated and sorted, so cluster membership has no
    incidental ordering.
"""

from datetime import UTC, date, datetime
from typing import Annotated, Any

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, model_validator

from veritas.contracts.enums import (
    ClaimType,
    ContradictionType,
    Polarity,
    Relation,
    SourceType,
)

_CONFIDENCE_DECIMALS = 6


def _round_confidence(value: float) -> float:
    return round(value, _CONFIDENCE_DECIMALS)


def _sorted_unique(values: list[str]) -> list[str]:
    return sorted(set(values))


def _require_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        raise ValueError("datetime must be timezone-aware (use timezone.utc)")
    return value.astimezone(UTC)


Confidence = Annotated[float, Field(ge=0.0, le=1.0), AfterValidator(_round_confidence)]
"""A probability in [0, 1], rounded to 6dp so serialization is reproducible."""

IdList = Annotated[list[str], AfterValidator(_sorted_unique)]
"""A set of IDs, canonicalized to sorted-unique order."""

UtcDatetime = Annotated[datetime, AfterValidator(_require_utc)]
"""A timezone-aware datetime, normalized to UTC."""


class ContractModel(BaseModel):
    """Base for every contract type: immutable, closed, and never whitespace-mangling."""

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        str_strip_whitespace=False,
        validate_assignment=True,
    )


class Source(ContractModel):
    """A publication venue or outlet. Phase 2 reads `metadata` for credibility features."""

    source_id: str = Field(min_length=1)
    uri: str = Field(min_length=1)
    title: str
    publisher: str | None = None
    published_at: date | None = None
    source_type: SourceType
    metadata: dict[str, Any] = Field(default_factory=dict)


class Document(ContractModel):
    """One ingested document, stored verbatim.

    `text` is byte-exact source text. It is never cleaned, dedented, unicode-folded,
    or whitespace-collapsed — every character offset in the graph indexes into it,
    so any lossy transform silently invalidates every EvidenceSpan.
    """

    doc_id: str = Field(min_length=1)
    source_id: str = Field(min_length=1)
    text: str
    ingested_at: UtcDatetime


class Chunk(ContractModel):
    """A retrieval unit carrying exact offsets back into its parent document."""

    chunk_id: str = Field(min_length=1)
    doc_id: str = Field(min_length=1)
    text: str
    start_char: int = Field(ge=0)
    end_char: int = Field(ge=0)
    embedding_id: int = Field(ge=0, description="Row index into the FAISS index")

    @model_validator(mode="after")
    def _check_span(self) -> "Chunk":
        if self.end_char <= self.start_char:
            raise ValueError(
                f"end_char ({self.end_char}) must be > start_char ({self.start_char})"
            )
        if len(self.text) != self.end_char - self.start_char:
            raise ValueError(
                f"text length {len(self.text)} does not match span width "
                f"{self.end_char - self.start_char}"
            )
        return self


class EvidenceSpan(ContractModel):
    """A half-open character range `[start_char, end_char)` into a Document's text.

    INVARIANT (the one Phase 2 depends on absolutely):
        document.text[span.start_char : span.end_char] == span.text

    The length check below catches most violations locally, without the document
    in hand. The full round-trip is asserted by
    `veritas.contracts.invariants.check_span_roundtrip` and by the property test
    in `tests/test_span_invariant.py`.
    """

    doc_id: str = Field(min_length=1)
    start_char: int = Field(ge=0)
    end_char: int = Field(ge=0)
    text: str = Field(min_length=1)

    @model_validator(mode="after")
    def _check_span(self) -> "EvidenceSpan":
        if self.end_char <= self.start_char:
            raise ValueError(
                f"end_char ({self.end_char}) must be > start_char ({self.start_char})"
            )
        if len(self.text) != self.end_char - self.start_char:
            raise ValueError(
                f"text length {len(self.text)} does not match span width "
                f"{self.end_char - self.start_char}"
            )
        return self


class RawClaim(ContractModel):
    """One atomic, decontextualized assertion extracted from a single document.

    Atomic: exactly one assertion. "X reduces Y in older adults but not younger
    ones" is two RawClaims, not one.

    Decontextualized: standalone-checkable. Pronouns and elliptical references are
    resolved, so Phase 2 never needs the parent document to understand the claim —
    only to verify it.
    """

    raw_claim_id: str = Field(min_length=1)
    doc_id: str = Field(min_length=1)
    source_id: str = Field(min_length=1)
    text: str = Field(min_length=1)
    evidence: list[EvidenceSpan] = Field(min_length=1)
    claim_type: ClaimType
    polarity: Polarity
    qualifiers: dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "Scope of the claim: population, dose, timeframe, effect_size, "
            "measurement, comparator. Phase 2 uses these to tell a real "
            "contradiction from a scope mismatch."
        ),
    )
    extraction_confidence: Confidence

    @model_validator(mode="after")
    def _evidence_belongs_to_doc(self) -> "RawClaim":
        for span in self.evidence:
            if span.doc_id != self.doc_id:
                raise ValueError(
                    f"evidence span doc_id {span.doc_id!r} does not match "
                    f"claim doc_id {self.doc_id!r}"
                )
        return self


class ClaimNode(ContractModel):
    """A cluster of RawClaims judged equivalent, across sources.

    Two claims that differ only in a qualifier are NOT equivalent — "reduces risk
    by 10%" and "by 40%" are different claims, as are "in adults" and "in
    children". Merging them destroys exactly the disagreement Phase 2 exists to
    surface, so canonicalization is deliberately conservative.
    """

    node_id: str = Field(min_length=1)
    canonical_text: str = Field(min_length=1)
    member_raw_claim_ids: IdList = Field(min_length=1)
    source_ids: IdList = Field(min_length=1, description="Distinct sources asserting this cluster")
    claim_type: ClaimType
    qualifiers: dict[str, Any] = Field(
        default_factory=dict, description="Union of member qualifiers"
    )
    cluster_confidence: Confidence


class ClaimEdge(ContractModel):
    """A directed relation between two ClaimNodes.

    Phase 1 defines this schema and emits nothing. Phase 2 populates it.
    """

    edge_id: str = Field(min_length=1)
    src_node_id: str = Field(min_length=1)
    dst_node_id: str = Field(min_length=1)
    relation: Relation
    confidence: Confidence
    evidence: list[EvidenceSpan] = Field(default_factory=list)
    contradiction_type: ContradictionType | None = None
    rationale: str = ""

    @model_validator(mode="after")
    def _contradiction_type_requires_refutes(self) -> "ClaimEdge":
        if self.contradiction_type is not None and self.relation != "refutes":
            raise ValueError(
                f"contradiction_type is only meaningful when relation == 'refutes', "
                f"got relation={self.relation!r}"
            )
        return self


class ClaimGraph(ContractModel):
    """The handoff artifact. Phase 1 emits populated `nodes` and an empty `edges`."""

    contract_version: str = Field(min_length=1)
    nodes: list[ClaimNode] = Field(default_factory=list)
    edges: list[ClaimEdge] = Field(default_factory=list)
    sources: list[Source] = Field(default_factory=list)
    build_metadata: dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "config_hash, model names, seeds, timestamps, and counts. "
            "Recorded so any reported metric can be traced to the run that produced it."
        ),
    )

    def node_index(self) -> dict[str, ClaimNode]:
        """`node_id` -> node. Phase 2 resolves edge endpoints through this."""
        return {n.node_id: n for n in self.nodes}

    def source_index(self) -> dict[str, Source]:
        """`source_id` -> source. Phase 2 resolves credibility features through this."""
        return {s.source_id: s for s in self.sources}


__all__ = [
    "Chunk",
    "ClaimEdge",
    "ClaimGraph",
    "ClaimNode",
    "Confidence",
    "ContractModel",
    "Document",
    "EvidenceSpan",
    "IdList",
    "RawClaim",
    "Source",
    "UtcDatetime",
]
