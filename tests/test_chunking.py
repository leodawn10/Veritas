"""Chunker unit tests — offsets are the whole point."""

from datetime import UTC, datetime
from itertools import pairwise

import pytest

from veritas.chunking.splitter import chunk_document, plan_chunk_spans
from veritas.contracts import Document

pytestmark = pytest.mark.contract

PARAMS = {"target_chars": 300, "overlap_chars": 50, "min_chars": 80}


def _doc(text: str) -> Document:
    return Document(
        doc_id="doc_test",
        source_id="src_test",
        text=text,
        ingested_at=datetime(2026, 8, 10, tzinfo=UTC),
    )


def _spans_are_exact(document: Document, **params) -> bool:
    return all(
        document.text[c.start_char : c.end_char] == c.text
        for c in chunk_document(document, **params)
    )


class TestOffsetExactness:
    def test_every_chunk_is_an_exact_slice(self):
        text = "\n\n".join(f"Paragraph {i}. " + "Body sentence. " * 12 for i in range(6))
        assert _spans_are_exact(_doc(text), **PARAMS)

    def test_exactness_holds_with_unicode(self):
        # A naive implementation that mixes byte and character offsets breaks
        # here and nowhere else.
        text = "Effect size was ±0.3 µg/dL (95% CI -0.1 to 0.7).\n\n" + "Résumé. " * 60
        assert _spans_are_exact(_doc(text), **PARAMS)

    def test_exactness_holds_with_windows_line_endings(self):
        text = "Title line.\r\n\r\n" + "Sentence about diet. " * 50
        assert _spans_are_exact(_doc(text), **PARAMS)

    def test_exactness_holds_with_leading_and_trailing_whitespace(self):
        text = "   \n\n  Leading whitespace is part of the offsets. " + "More text. " * 40
        assert _spans_are_exact(_doc(text), **PARAMS)


class TestStructureAwareness:
    def test_short_document_is_one_chunk(self):
        chunks = list(chunk_document(_doc("A single short abstract sentence."), **PARAMS))
        assert len(chunks) == 1
        assert chunks[0].start_char == 0

    def test_paragraph_boundaries_are_preferred(self):
        # Two paragraphs that each fit comfortably should not be cut mid-sentence.
        a = "First paragraph. " * 12
        b = "Second paragraph. " * 12
        chunks = list(chunk_document(_doc(f"{a.strip()}\n\n{b.strip()}"), **PARAMS))
        assert len(chunks) >= 2
        assert all(c.text.strip() for c in chunks)

    def test_oversized_sentence_is_hard_split_rather_than_dropped(self):
        text = "word " * 400  # one 2000-char "sentence" with no terminator
        chunks = list(chunk_document(_doc(text), **PARAMS))
        assert len(chunks) > 1
        # Nothing may be lost: the union of spans must cover the document.
        assert chunks[0].start_char == 0
        assert chunks[-1].end_char == len(text)

    def test_empty_and_whitespace_documents_yield_no_chunks(self):
        assert list(chunk_document(_doc(""), **PARAMS)) == []
        assert list(chunk_document(_doc("   \n\n  \t "), **PARAMS)) == []

    def test_no_runt_trailing_chunk(self):
        text = "Sentence one is reasonably long here. " * 20 + "\n\nTiny."
        chunks = list(chunk_document(_doc(text), **PARAMS))
        assert all(len(c.text) >= PARAMS["min_chars"] for c in chunks) or len(chunks) == 1


class TestCoverageAndOrdering:
    def test_chunks_cover_the_document_without_gaps(self):
        text = "\n\n".join("Paragraph body sentence. " * 8 for _ in range(5))
        chunks = list(chunk_document(_doc(text), **PARAMS))
        assert chunks[0].start_char == 0
        assert chunks[-1].end_char == len(text)
        # Consecutive chunks must touch or overlap — never leave a hole, because
        # a claim living in a gap would be unreachable by retrieval.
        for a, b in pairwise(chunks):
            assert b.start_char <= a.end_char, "gap between chunks"

    def test_embedding_ids_are_contiguous_from_the_offset(self):
        text = "\n\n".join("Body sentence here. " * 10 for _ in range(4))
        chunks = list(chunk_document(_doc(text), first_embedding_id=100, **PARAMS))
        assert [c.embedding_id for c in chunks] == list(range(100, 100 + len(chunks)))

    def test_chunk_ids_are_deterministic(self):
        text = "\n\n".join("Body sentence here. " * 10 for _ in range(4))
        first = [c.chunk_id for c in chunk_document(_doc(text), **PARAMS)]
        second = [c.chunk_id for c in chunk_document(_doc(text), **PARAMS)]
        assert first == second


class TestPlanSpans:
    def test_spans_are_within_bounds_and_ordered(self):
        text = "\n\n".join("Sentence. " * 30 for _ in range(4))
        spans = plan_chunk_spans(text, **PARAMS)
        for start, end in spans:
            assert 0 <= start < end <= len(text)
        assert spans == sorted(spans)
