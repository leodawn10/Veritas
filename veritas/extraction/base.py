"""Common extractor interface and the shared span-grounding step.

Both extractors emit `CandidateClaim`s — a claim plus a quote it asserts is
verbatim. Grounding those candidates into `RawClaim`s is done once, here, so the
alignment threshold, the rejection accounting, and the invariant guarantee are
identical no matter which extractor produced the candidate.
"""

from dataclasses import dataclass, field
from typing import Any, Protocol

from veritas.contracts import Document, RawClaim, raw_claim_id
from veritas.contracts.enums import ClaimType, Polarity
from veritas.extraction.span_align import align_to_span


@dataclass(frozen=True)
class CandidateClaim:
    """A claim before its evidence has been grounded to real offsets."""

    text: str
    evidence_quote: str
    claim_type: ClaimType
    polarity: Polarity
    qualifiers: dict[str, Any] = field(default_factory=dict)
    confidence: float = 0.8


@dataclass
class GroundingReport:
    """Accounting for the span-alignment step. The rejection rate is reported."""

    candidates: int = 0
    grounded: int = 0
    rejected_low_alignment: int = 0
    rejected_low_confidence: int = 0
    rejected_empty: int = 0
    exact_matches: int = 0
    alignment_scores: list[float] = field(default_factory=list)

    @property
    def rejection_rate(self) -> float:
        if self.candidates == 0:
            return 0.0
        return 1.0 - (self.grounded / self.candidates)

    @property
    def exact_match_rate(self) -> float:
        if self.grounded == 0:
            return 0.0
        return self.exact_matches / self.grounded

    @property
    def mean_alignment_score(self) -> float:
        if not self.alignment_scores:
            return 0.0
        return sum(self.alignment_scores) / len(self.alignment_scores)

    def summary(self) -> dict[str, float | int]:
        return {
            "candidates": self.candidates,
            "grounded": self.grounded,
            "rejected_low_alignment": self.rejected_low_alignment,
            "rejected_low_confidence": self.rejected_low_confidence,
            "rejected_empty": self.rejected_empty,
            "rejection_rate": round(self.rejection_rate, 4),
            "exact_match_rate": round(self.exact_match_rate, 4),
            "mean_alignment_score": round(self.mean_alignment_score, 4),
        }

    def merge(self, other: "GroundingReport") -> None:
        self.candidates += other.candidates
        self.grounded += other.grounded
        self.rejected_low_alignment += other.rejected_low_alignment
        self.rejected_low_confidence += other.rejected_low_confidence
        self.rejected_empty += other.rejected_empty
        self.exact_matches += other.exact_matches
        self.alignment_scores.extend(other.alignment_scores)


class ClaimExtractor(Protocol):
    """Anything that proposes candidate claims for a document."""

    name: str

    def extract(self, document: Document, title: str) -> list[CandidateClaim]:
        ...


def ground_candidates(
    candidates: list[CandidateClaim],
    document: Document,
    source_id: str,
    *,
    alignment_threshold: float,
    min_confidence: float,
) -> tuple[list[RawClaim], GroundingReport]:
    """Turn candidates into RawClaims with exact spans, rejecting what cannot ground."""
    report = GroundingReport(candidates=len(candidates))
    claims: list[RawClaim] = []
    seen_ids: set[str] = set()

    for candidate in candidates:
        if not candidate.text.strip() or not candidate.evidence_quote.strip():
            report.rejected_empty += 1
            continue
        if candidate.confidence < min_confidence:
            report.rejected_low_confidence += 1
            continue

        span, alignment = align_to_span(
            document.doc_id,
            document.text,
            candidate.evidence_quote,
            threshold=alignment_threshold,
        )
        report.alignment_scores.append(alignment.score)
        if span is None:
            report.rejected_low_alignment += 1
            continue
        if alignment.exact:
            report.exact_matches += 1

        claim_id = raw_claim_id(
            document.doc_id, candidate.text, span.start_char, span.end_char
        )
        if claim_id in seen_ids:
            # Same claim text grounded at the same span twice: a duplicate, not
            # a second piece of evidence.
            continue
        seen_ids.add(claim_id)

        claims.append(
            RawClaim(
                raw_claim_id=claim_id,
                doc_id=document.doc_id,
                source_id=source_id,
                text=candidate.text.strip(),
                evidence=[span],
                claim_type=candidate.claim_type,
                polarity=candidate.polarity,
                qualifiers={k: v for k, v in candidate.qualifiers.items() if v},
                extraction_confidence=min(1.0, max(0.0, candidate.confidence)),
            )
        )
        report.grounded += 1

    return claims, report


__all__ = [
    "CandidateClaim",
    "ClaimExtractor",
    "GroundingReport",
    "ground_candidates",
]
