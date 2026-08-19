"""Span alignment: fuzzy locate, exact slice.

The contract Phase 2 relies on is that a span's text is always a real slice of
the document. Alignment may be approximate; the resulting span may not.
"""

import pytest

from veritas.config import Settings
from veritas.extraction.base import CandidateClaim, ground_candidates
from veritas.extraction.span_align import align_quote, align_to_span

pytestmark = pytest.mark.contract

DOC = (
    "Vitamin D and Fracture Risk\n\n"
    "In this randomized trial, vitamin D supplementation (2000 IU/day) reduced "
    "hip fracture risk by 10% in adults over 65 (HR 0.90, 95% CI 0.82-0.99). "
    "No effect was observed in younger adults."
)
THRESHOLD = 0.92


class TestExactMatch:
    def test_exact_quote_is_located(self):
        quote = "reduced hip fracture risk by 10% in adults over 65"
        alignment = align_quote(DOC, quote, threshold=THRESHOLD)
        assert alignment.exact
        assert alignment.score == 1.0
        assert DOC[alignment.start : alignment.end] == quote


class TestFuzzyMatch:
    """The realistic LLM failure modes: near-verbatim, not verbatim."""

    def test_normalized_unicode_dash_still_aligns(self):
        quote = "95% CI 0.82–0.99"  # en dash instead of hyphen
        span, _ = align_to_span("d", DOC, quote, threshold=0.85)
        assert span is not None
        # The span text comes from the document, not the model, so it carries
        # the document's hyphen — the invariant holds despite the mismatch.
        assert DOC[span.start_char : span.end_char] == span.text
        assert "0.82-0.99" in span.text

    def test_collapsed_whitespace_still_aligns(self):
        quote = "vitamin  D   supplementation (2000 IU/day)  reduced"
        span, _ = align_to_span("d", DOC, quote, threshold=0.85)
        assert span is not None
        assert DOC[span.start_char : span.end_char] == span.text

    def test_minor_typo_still_aligns(self):
        quote = "No effect was observd in younger adults."
        span, _ = align_to_span("d", DOC, quote, threshold=0.90)
        assert span is not None
        assert DOC[span.start_char : span.end_char] == span.text

    def test_span_never_starts_or_ends_on_whitespace(self):
        span, _ = align_to_span("d", DOC, "  reduced hip fracture risk  ", threshold=0.85)
        assert span is not None
        assert not span.text[0].isspace()
        assert not span.text[-1].isspace()


class TestRejection:
    def test_fabricated_quote_is_rejected(self):
        # A hallucinated quote must not be force-fitted onto some vaguely
        # similar region of the document.
        span, alignment = align_to_span(
            "d", DOC, "Vitamin D cures cancer in laboratory mice.", threshold=THRESHOLD
        )
        assert span is None
        assert alignment.score < THRESHOLD

    def test_empty_quote_is_rejected(self):
        span, _ = align_to_span("d", DOC, "   ", threshold=THRESHOLD)
        assert span is None

    def test_threshold_is_respected(self):
        quote = "vitamin D supplementation lowered fractures somewhat in the elderly"
        strict, _ = align_to_span("d", DOC, quote, threshold=0.99)
        assert strict is None


class TestGroundingProducesValidClaims:
    def _settings(self, tmp_path) -> Settings:
        return Settings(artifacts_dir=tmp_path, cache_dir=tmp_path / "c")

    def test_grounded_claims_satisfy_the_span_invariant(self, tmp_path):
        from datetime import UTC, datetime

        from veritas.contracts import Document

        document = Document(
            doc_id="doc_1", source_id="src_1", text=DOC, ingested_at=datetime.now(UTC)
        )
        candidates = [
            CandidateClaim(
                text="Vitamin D supplementation reduces hip fracture risk in adults over 65.",
                evidence_quote="reduced hip fracture risk by 10% in adults over 65",
                claim_type="causal",
                polarity="affirm",
                qualifiers={"population": "adults over 65", "effect_size": "10%"},
                confidence=0.9,
            ),
            CandidateClaim(
                text="This claim cannot be grounded.",
                evidence_quote="A sentence that appears nowhere in this document at all.",
                claim_type="causal",
                polarity="affirm",
                confidence=0.9,
            ),
        ]
        claims, report = ground_candidates(
            candidates, document, "src_1", alignment_threshold=THRESHOLD, min_confidence=0.5
        )
        assert len(claims) == 1
        assert report.rejected_low_alignment == 1
        assert report.rejection_rate == 0.5
        for claim in claims:
            for span in claim.evidence:
                assert DOC[span.start_char : span.end_char] == span.text

    def test_low_confidence_candidates_are_rejected(self, tmp_path):
        from datetime import UTC, datetime

        from veritas.contracts import Document

        document = Document(
            doc_id="doc_1", source_id="src_1", text=DOC, ingested_at=datetime.now(UTC)
        )
        candidates = [
            CandidateClaim(
                text="Weakly held claim.",
                evidence_quote="No effect was observed in younger adults.",
                claim_type="causal",
                polarity="negate",
                confidence=0.2,
            )
        ]
        claims, report = ground_candidates(
            candidates, document, "src_1", alignment_threshold=THRESHOLD, min_confidence=0.5
        )
        assert claims == []
        assert report.rejected_low_confidence == 1
