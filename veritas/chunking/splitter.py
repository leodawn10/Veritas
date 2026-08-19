"""Structure-aware chunking that carries exact character offsets.

Every chunk satisfies `document.text[start_char:end_char] == chunk.text`. That is
enforced by construction: chunks are produced by *slicing* the document at
computed offsets, never by joining pieces back together. Joining is how offset
bugs happen — the moment you `"\\n\\n".join(paragraphs)` you have invented text
that may not match the source separator, and every downstream offset is a lie.

Boundaries are chosen in priority order:
  1. paragraph breaks (blank lines) — the natural unit of an abstract
  2. sentence ends, when a paragraph alone exceeds the target size
  3. a hard character cut, only when a single sentence is longer than the target

Overlap is applied by moving the *start* offset backwards, so overlapping chunks
remain exact slices.
"""

import re
from collections.abc import Iterator
from itertools import pairwise

from veritas.contracts import Chunk, Document, chunk_id

# A paragraph break: a newline, optional horizontal whitespace, another newline.
_PARAGRAPH_BREAK = re.compile(r"\n[ \t]*\n")

# Sentence terminator followed by whitespace and a capital/digit/opening quote.
# Deliberately conservative: over-splitting costs a little retrieval precision,
# but a wrong offset costs correctness.
_SENTENCE_END = re.compile(r"(?<=[.!?])[ \t]+(?=[A-Z0-9\"'(\[])")


def _paragraph_spans(text: str) -> list[tuple[int, int]]:
    """Half-open [start, end) spans of paragraphs, excluding the separators."""
    spans: list[tuple[int, int]] = []
    cursor = 0
    for match in _PARAGRAPH_BREAK.finditer(text):
        if match.start() > cursor:
            spans.append((cursor, match.start()))
        cursor = match.end()
    if cursor < len(text):
        spans.append((cursor, len(text)))
    return [(s, e) for s, e in spans if e > s]


def _sentence_spans(text: str, start: int, end: int) -> list[tuple[int, int]]:
    """Split [start, end) into sentence spans, offsets absolute to `text`."""
    segment = text[start:end]
    cuts = [0]
    for match in _SENTENCE_END.finditer(segment):
        cuts.append(match.end())
    cuts.append(len(segment))
    spans: list[tuple[int, int]] = []
    for a, b in pairwise(cuts):
        if b > a:
            spans.append((start + a, start + b))
    return spans


def _hard_split(start: int, end: int, target: int) -> list[tuple[int, int]]:
    """Last resort for a single sentence longer than the target size."""
    spans: list[tuple[int, int]] = []
    cursor = start
    while cursor < end:
        spans.append((cursor, min(cursor + target, end)))
        cursor += target
    return spans


def _units(text: str, target: int) -> list[tuple[int, int]]:
    """Atomic units to pack into chunks: paragraphs, split further if oversized."""
    units: list[tuple[int, int]] = []
    for p_start, p_end in _paragraph_spans(text):
        if p_end - p_start <= target:
            units.append((p_start, p_end))
            continue
        for s_start, s_end in _sentence_spans(text, p_start, p_end):
            if s_end - s_start <= target:
                units.append((s_start, s_end))
            else:
                units.extend(_hard_split(s_start, s_end, target))
    return units


def plan_chunk_spans(
    text: str, *, target_chars: int, overlap_chars: int, min_chars: int
) -> list[tuple[int, int]]:
    """Compute chunk spans for `text`. Pure offset arithmetic — no string building."""
    if not text.strip():
        return []

    units = _units(text, target_chars)
    if not units:
        return []

    spans: list[tuple[int, int]] = []
    current_start, current_end = units[0]

    for unit_start, unit_end in units[1:]:
        # Measure from the current chunk's start to the candidate's end so the
        # separator characters between units are counted — they are part of the
        # slice we will take.
        if unit_end - current_start <= target_chars:
            current_end = unit_end
        else:
            spans.append((current_start, current_end))
            back = max(0, overlap_chars)
            current_start = max(spans[-1][0], unit_start - back)
            current_end = unit_end
    spans.append((current_start, current_end))

    # Fold a runt trailing chunk into its predecessor rather than emitting a
    # fragment that retrieval can match but no reader can interpret.
    if len(spans) > 1 and spans[-1][1] - spans[-1][0] < min_chars:
        _, last_end = spans.pop()
        prev_start, _ = spans.pop()
        spans.append((prev_start, last_end))

    return spans


def chunk_document(
    document: Document,
    *,
    target_chars: int,
    overlap_chars: int,
    min_chars: int,
    first_embedding_id: int = 0,
) -> Iterator[Chunk]:
    """Yield exact-offset chunks for one document."""
    spans = plan_chunk_spans(
        document.text,
        target_chars=target_chars,
        overlap_chars=overlap_chars,
        min_chars=min_chars,
    )
    for offset, (start, end) in enumerate(spans):
        yield Chunk(
            chunk_id=chunk_id(document.doc_id, start, end),
            doc_id=document.doc_id,
            # The slice IS the text. This is the line that makes the invariant
            # true by construction.
            text=document.text[start:end],
            start_char=start,
            end_char=end,
            embedding_id=first_embedding_id + offset,
        )


__all__ = ["chunk_document", "plan_chunk_spans"]
