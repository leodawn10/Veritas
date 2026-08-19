"""The service interface Phase 2 calls into.

Phase 1 ships a concrete implementation; Phase 2 depends only on this Protocol,
so it can be stubbed in tests without a FAISS index or a SQLite file.
"""

from typing import Any, Protocol, runtime_checkable

from veritas.contracts.models import Chunk, ClaimNode, Document, RawClaim


@runtime_checkable
class RetrievalService(Protocol):
    """Read-side access to the corpus and the claim graph."""

    def search(
        self, query: str, k: int = 20, *, filters: dict[str, Any] | None = None
    ) -> list[Chunk]:
        """Hybrid (BM25 + dense) retrieval with cross-encoder reranking.

        Returns at most `k` chunks in descending relevance order. `filters` is an
        optional conjunctive filter over source metadata, e.g.
        `{"source_type": "peer_reviewed"}`; unknown keys raise rather than
        silently matching everything.
        """
        ...

    def get_document(self, doc_id: str) -> Document:
        """Fetch a document by ID. Raises `KeyError` if absent."""
        ...

    def get_span(self, doc_id: str, start: int, end: int) -> str:
        """Return `document.text[start:end]` exactly.

        This is the verification primitive: Phase 2 calls it to confirm that a
        quoted piece of evidence really appears where a span claims it does.
        Raises `KeyError` for an unknown doc, `IndexError` for an out-of-range
        span.
        """
        ...

    def get_raw_claim(self, raw_claim_id: str) -> RawClaim:
        """Fetch a raw claim by ID. Raises `KeyError` if absent.

        Without this, a `ClaimNode` is a dead end: it carries
        `member_raw_claim_ids` as bare strings, and the `EvidenceSpan`s live on
        the `RawClaim`. Phase 2 needs them to populate `ClaimEdge.evidence`, so
        this is the node -> evidence path.
        """
        ...

    def neighbors_of_claim(self, node_id: str, k: int = 25) -> list[ClaimNode]:
        """Embedding-based blocking: the `k` nearest other nodes to `node_id`.

        This exists so Phase 2 never has to consider all O(n^2) node pairs when
        looking for contradictions. The returned list excludes `node_id` itself
        and is ordered by decreasing similarity. Raises `KeyError` if the node is
        unknown.
        """
        ...


__all__ = ["RetrievalService"]
