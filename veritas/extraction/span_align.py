"""Align a model-quoted evidence string back to real character offsets.

An LLM asked to quote its evidence will usually quote *almost* verbatim: it
normalizes a unicode dash, drops a bracketed citation, fixes a typo, or collapses
whitespace. A naive `document.text.find(quote)` therefore fails on a large
fraction of otherwise-good extractions, and — far worse — a *near* match that is
accepted without re-deriving offsets produces an EvidenceSpan whose text does not
match the document. That is the one failure this system cannot tolerate.

The rule here: fuzzy matching is used only to *locate* the quote. The span text
is then always taken as a slice of the document, never from the model output. So
alignment can be approximate; the resulting span is exact by construction.

Claims whose best alignment scores below the threshold are rejected outright, and
the rejection rate is reported rather than hidden.
"""

from dataclasses import dataclass

from rapidfuzz import fuzz

from veritas.contracts import EvidenceSpan


@dataclass(frozen=True)
class Alignment:
    """Result of trying to locate a quote inside a document."""

    start: int
    end: int
    score: float
    exact: bool

    @property
    def accepted(self) -> bool:
        return self.start < self.end


NO_ALIGNMENT = Alignment(start=0, end=0, score=0.0, exact=False)


def _trim_to_content(text: str, start: int, end: int) -> tuple[int, int]:
    """Shrink a span so it neither starts nor ends on whitespace."""
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def align_quote(document_text: str, quote: str, *, threshold: float) -> Alignment:
    """Locate `quote` in `document_text`. `threshold` is a 0-1 similarity ratio."""
    quote = quote.strip()
    if not quote or not document_text:
        return NO_ALIGNMENT

    # Exact match first: it is both the common case and the cheapest.
    exact_at = document_text.find(quote)
    if exact_at >= 0:
        return Alignment(exact_at, exact_at + len(quote), 1.0, exact=True)

    # partial_ratio_alignment finds the best-matching window of the longer
    # string, which is exactly the "quote lives somewhere in this document"
    # problem. It returns the window bounds in the destination.
    result = fuzz.partial_ratio_alignment(quote, document_text)
    if result is None:
        return NO_ALIGNMENT

    score = result.score / 100.0
    if score < threshold:
        return Alignment(0, 0, score, exact=False)

    start, end = _trim_to_content(document_text, result.dest_start, result.dest_end)
    if end <= start:
        return Alignment(0, 0, score, exact=False)
    return Alignment(start, end, score, exact=False)


def align_to_span(
    doc_id: str, document_text: str, quote: str, *, threshold: float
) -> tuple[EvidenceSpan | None, Alignment]:
    """Align and build an `EvidenceSpan`, or return None with the failed alignment.

    The span's text is sliced from the document, so the invariant holds even
    though the match was fuzzy.
    """
    alignment = align_quote(document_text, quote, threshold=threshold)
    if not alignment.accepted:
        return None, alignment
    span = EvidenceSpan(
        doc_id=doc_id,
        start_char=alignment.start,
        end_char=alignment.end,
        text=document_text[alignment.start : alignment.end],
    )
    return span, alignment


__all__ = ["NO_ALIGNMENT", "Alignment", "align_quote", "align_to_span"]
