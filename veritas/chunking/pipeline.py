"""Chunk every document in the store, assigning contiguous embedding ids."""

from dataclasses import dataclass

from veritas.chunking.splitter import chunk_document
from veritas.config import Settings
from veritas.contracts import Chunk
from veritas.logging import get_logger
from veritas.store import CorpusStore

log = get_logger(__name__)


@dataclass
class ChunkReport:
    documents: int
    chunks: int
    mean_chunk_chars: float
    min_chunk_chars: int
    max_chunk_chars: int


def chunk_corpus(store: CorpusStore, settings: Settings) -> tuple[list[Chunk], ChunkReport]:
    """Chunk all documents. `embedding_id` is the FAISS row index, assigned here."""
    chunks: list[Chunk] = []
    documents = 0
    for document in store.iter_documents():
        documents += 1
        chunks.extend(
            chunk_document(
                document,
                target_chars=settings.chunk_target_chars,
                overlap_chars=settings.chunk_overlap_chars,
                min_chars=settings.chunk_min_chars,
                first_embedding_id=len(chunks),
            )
        )

    sizes = [len(c.text) for c in chunks] or [0]
    report = ChunkReport(
        documents=documents,
        chunks=len(chunks),
        mean_chunk_chars=round(sum(sizes) / len(sizes), 1),
        min_chunk_chars=min(sizes),
        max_chunk_chars=max(sizes),
    )
    return chunks, report


__all__ = ["ChunkReport", "chunk_corpus"]
