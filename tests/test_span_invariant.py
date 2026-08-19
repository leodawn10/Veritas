"""THE non-negotiable test: EvidenceSpan round-trips over the real corpus.

The spec requires a property test asserting the invariant for 1000 random spans
across the corpus. Downstream verification is impossible without exact offsets —
if this fails, every quote Phase 2 shows a user is potentially fabricated.

Two layers:
  * `hypothesis` drives the generic property over generated documents, which
    catches unicode and boundary bugs a fixed corpus never would;
  * an explicit 1000-span sample runs against the real `corpus.sqlite`, which
    catches ingestion bugs that only appear in real text.

The corpus test skips (loudly) when the corpus has not been built, so a fresh
clone without network still runs the suite.
"""

import random

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from veritas.chunking.splitter import chunk_document
from veritas.config import load_settings
from veritas.contracts import EvidenceSpan, check_span_roundtrip
from veritas.store import CorpusStore

pytestmark = pytest.mark.contract

RANDOM_SPAN_SAMPLES = 1000
SEED = 20260810


# Text likely to break naive offset handling: combining marks, astral-plane
# characters, mixed line endings, and the separators the chunker keys on.
# Hypothesis' `alphabet` takes single characters, so multi-character sequences
# like CRLF and blank lines are composed by joining fragments instead.
_CHARS = st.sampled_from(
    [
        *list("abcdefghij ABCDEFG 0123456789.!?,;:()[]\"'"),
        "\n", "\r", "\t", "±", "µ", "é", "—", "\u0301", "😀", "≥", "½",
    ]
)
_TEXT = st.lists(
    st.one_of(
        st.text(alphabet=_CHARS, min_size=1, max_size=60),
        # Explicit separator fragments so paragraph breaks and CRLF line
        # endings actually occur, rather than appearing once in a blue moon.
        st.sampled_from(["\n\n", "\r\n", "\r\n\r\n", "\n \n", ". ", "! "]),
    ),
    min_size=1,
    max_size=25,
).map("".join).filter(lambda s: len(s) >= 1)


@given(text=_TEXT, data=st.data())
@settings(max_examples=300, deadline=None)
def test_arbitrary_span_roundtrips(text: str, data: st.DataObject) -> None:
    """Any [start, end) slice of any text satisfies the invariant when built from a slice."""
    start = data.draw(st.integers(min_value=0, max_value=max(0, len(text) - 1)))
    end = data.draw(st.integers(min_value=start + 1, max_value=len(text)))
    span = EvidenceSpan(
        doc_id="doc_prop", start_char=start, end_char=end, text=text[start:end]
    )
    assert check_span_roundtrip(span, text) == []


@given(text=_TEXT)
@settings(max_examples=200, deadline=None)
def test_chunker_output_always_roundtrips(text: str) -> None:
    """The chunker never produces a chunk whose text disagrees with its offsets."""
    from datetime import UTC, datetime

    from veritas.contracts import Document

    document = Document(
        doc_id="doc_prop",
        source_id="src_prop",
        text=text,
        ingested_at=datetime(2026, 8, 10, tzinfo=UTC),
    )
    for chunk in chunk_document(
        document, target_chars=200, overlap_chars=40, min_chars=50
    ):
        assert document.text[chunk.start_char : chunk.end_char] == chunk.text


def _corpus_store() -> CorpusStore:
    settings = load_settings()
    if not settings.corpus_db.exists():
        pytest.skip(f"corpus not built at {settings.corpus_db}; run `veritas ingest` first")
    return CorpusStore(settings.corpus_db)


def test_thousand_random_spans_across_the_real_corpus() -> None:
    """1000 random spans drawn from real documents must round-trip exactly."""
    store = _corpus_store()
    try:
        documents = list(store.iter_documents())
        assert documents, "corpus is empty"

        rng = random.Random(SEED)
        violations: list[str] = []
        checked = 0

        while checked < RANDOM_SPAN_SAMPLES:
            document = rng.choice(documents)
            if len(document.text) < 2:
                continue
            start = rng.randrange(0, len(document.text) - 1)
            end = rng.randrange(start + 1, len(document.text) + 1)
            span = EvidenceSpan(
                doc_id=document.doc_id,
                start_char=start,
                end_char=end,
                text=document.text[start:end],
            )
            violations.extend(check_span_roundtrip(span, document.text))
            # Also verify the span survives a round trip through SQLite, which
            # is where an encoding bug would actually bite.
            assert store.get_span(document.doc_id, start, end) == span.text
            checked += 1

        assert violations == [], f"{len(violations)} span violations: {violations[:5]}"
        assert checked == RANDOM_SPAN_SAMPLES
    finally:
        store.close()


def test_every_chunk_in_the_corpus_roundtrips() -> None:
    """Not a sample — every stored chunk, checked against its document."""
    store = _corpus_store()
    try:
        chunks = list(store.iter_chunks())
        if not chunks:
            pytest.skip("no chunks stored; run `veritas index` first")
        texts = {d.doc_id: d.text for d in store.iter_documents()}
        bad = [
            c.chunk_id
            for c in chunks
            if texts[c.doc_id][c.start_char : c.end_char] != c.text
        ]
        assert bad == [], f"{len(bad)} chunks disagree with their offsets"
    finally:
        store.close()
