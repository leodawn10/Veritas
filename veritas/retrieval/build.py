"""Build the retrieval indexes: chunk, embed, write FAISS + BM25."""

from dataclasses import dataclass

from veritas.chunking.pipeline import ChunkReport, chunk_corpus
from veritas.config import Settings
from veritas.logging import get_logger
from veritas.retrieval.embeddings import Embedder, build_faiss_index
from veritas.retrieval.service import bm25_path
from veritas.retrieval.sparse import Bm25Index
from veritas.store import CorpusStore

log = get_logger(__name__)


@dataclass
class IndexReport:
    chunks: ChunkReport
    embedding_dim: int
    faiss_rows: int
    bm25_documents: int


def build_indexes(store: CorpusStore, settings: Settings) -> IndexReport:
    chunks, chunk_report = chunk_corpus(store, settings)
    if not chunks:
        raise RuntimeError("no chunks produced; is the corpus ingested?")
    store.add_chunks(chunks)
    log.info("stored %d chunks from %d documents", len(chunks), chunk_report.documents)

    # Chunks are written in embedding_id order, and FAISS row i must be
    # embedding_id i, so sort explicitly rather than trusting insertion order.
    ordered = sorted(chunks, key=lambda c: c.embedding_id)
    assert [c.embedding_id for c in ordered] == list(range(len(ordered)))

    embedder = Embedder(settings.embedding_model, seed=settings.seed)
    log.info("embedding %d chunks with %s", len(ordered), settings.embedding_model)
    vectors = embedder.encode_passages([c.text for c in ordered])
    build_faiss_index(vectors, settings.faiss_index)

    bm25 = Bm25Index.build([c.embedding_id for c in ordered], [c.text for c in ordered])
    bm25.save(bm25_path(settings))
    log.info("wrote BM25 index -> %s", bm25_path(settings))

    return IndexReport(
        chunks=chunk_report,
        embedding_dim=int(vectors.shape[1]),
        faiss_rows=int(vectors.shape[0]),
        bm25_documents=len(ordered),
    )


__all__ = ["IndexReport", "build_indexes"]
