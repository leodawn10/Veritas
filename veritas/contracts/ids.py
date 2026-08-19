"""Deterministic identifier construction.

Every `*_id` in the contract is derived from content, never from a counter or a
UUID, so the same corpus rebuilds to byte-identical IDs on any machine. Phase 2
can recompute an ID to verify provenance.

Format: ``<prefix>_<first 16 hex chars of sha256>``.

The digest is taken over the NFC-normalized parts joined by ``\\x1f`` (ASCII unit
separator), a byte that cannot appear in the inputs, so ``("ab", "c")`` and
``("a", "bc")`` never collide.
"""

import hashlib
import unicodedata
from typing import Final

_SEP: Final = "\x1f"
_ID_HEX_LEN: Final = 16


def content_digest(*parts: str) -> str:
    """Full sha256 hex digest over the unit-separator-joined, NFC-normalized parts."""
    joined = _SEP.join(unicodedata.normalize("NFC", p) for p in parts)
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()


def stable_id(prefix: str, *parts: str) -> str:
    """A deterministic, prefixed identifier derived from `parts`.

    >>> stable_id("doc", "https://example.org/a", "body text")
    'doc_...'
    """
    if not prefix:
        raise ValueError("stable_id requires a non-empty prefix")
    if not parts:
        raise ValueError("stable_id requires at least one content part")
    return f"{prefix}_{content_digest(*parts)[:_ID_HEX_LEN]}"


def source_id(uri: str) -> str:
    """Stable source ID. Keyed on URI alone: the same URI is the same source."""
    return stable_id("src", uri)


def document_id(source_id_: str, text: str) -> str:
    """Stable document ID. Changing the verbatim text yields a new document."""
    return stable_id("doc", source_id_, text)


def chunk_id(doc_id: str, start_char: int, end_char: int) -> str:
    """Stable chunk ID. Keyed on the span, not the text, so it survives re-embedding."""
    return stable_id("chk", doc_id, str(start_char), str(end_char))


def raw_claim_id(doc_id: str, claim_text: str, start_char: int, end_char: int) -> str:
    """Stable raw-claim ID, keyed on its text and its primary evidence span."""
    return stable_id("rc", doc_id, claim_text, str(start_char), str(end_char))


def node_id(member_raw_claim_ids: list[str]) -> str:
    """Stable node ID, keyed on the sorted membership set of the cluster.

    Recomputing this is how `make verify-handoff` proves a node's ID matches the
    members it actually carries.
    """
    if not member_raw_claim_ids:
        raise ValueError("a ClaimNode must have at least one member raw claim")
    return stable_id("node", *sorted(set(member_raw_claim_ids)))


def edge_id(src_node_id: str, dst_node_id: str, relation: str) -> str:
    """Stable edge ID. Phase 2 owns edge creation; the ID scheme is fixed here."""
    return stable_id("edge", src_node_id, dst_node_id, relation)


__all__ = [
    "chunk_id",
    "content_digest",
    "document_id",
    "edge_id",
    "node_id",
    "raw_claim_id",
    "source_id",
    "stable_id",
]
