"""`RetrievalService` implementation — the object Phase 2 receives.

Search is BM25 + dense, fused with RRF, then cross-encoder reranked. Each stage
can be disabled independently, which is what makes the M3 ablation table
possible: the same code path produces the BM25-only, dense-only, hybrid, and
hybrid+rerank numbers, so the comparison is not confounded by four different
implementations.
"""

from pathlib import Path
from typing import Any

import numpy as np

from veritas.config import Settings
from veritas.contracts import Chunk, ClaimNode, Document, RawClaim
from veritas.logging import get_logger
from veritas.retrieval.embeddings import Embedder, load_faiss_index
from veritas.retrieval.fusion import CrossEncoderReranker, reciprocal_rank_fusion
from veritas.retrieval.sparse import Bm25Index
from veritas.store import CorpusStore

log = get_logger(__name__)


def bm25_path(settings: Settings) -> Path:
    return settings.artifacts_dir / "bm25.pkl"


def node_index_path(settings: Settings) -> Path:
    return settings.artifacts_dir / "nodes.faiss"


class HybridRetrievalService:
    """Concrete `RetrievalService`. Satisfies the frozen Protocol."""

    def __init__(
        self,
        store: CorpusStore,
        settings: Settings,
        *,
        embedder: Embedder | None = None,
        reranker: CrossEncoderReranker | None = None,
        load_indexes: bool = True,
    ) -> None:
        self.store = store
        self.settings = settings
        self.embedder = embedder or Embedder(settings.embedding_model, seed=settings.seed)
        self._reranker = reranker
        self._faiss: Any = None
        self._bm25: Bm25Index | None = None
        self._node_faiss: Any = None
        self._node_ids: list[str] = []
        self._node_vectors: Any = None
        if load_indexes:
            self._load()

    def _load(self) -> None:
        chunk_count = self.store.counts()["chunks"]
        self._faiss = load_faiss_index(self.settings.faiss_index, expected_rows=chunk_count)
        self._bm25 = Bm25Index.load(bm25_path(self.settings))

    @property
    def reranker(self) -> CrossEncoderReranker:
        if self._reranker is None:
            self._reranker = CrossEncoderReranker(
                self.settings.reranker_model, seed=self.settings.seed
            )
        return self._reranker

    # -- retrieval stages ---------------------------------------------------

    def _dense_search(self, query: str, k: int) -> list[int]:
        vector = self.embedder.encode_queries([query])
        _, indices = self._faiss.search(vector, k)
        return [int(i) for i in indices[0] if i >= 0]

    def _sparse_search(self, query: str, k: int) -> list[int]:
        assert self._bm25 is not None
        return [eid for eid, _ in self._bm25.search(query, k)]

    def search_ids(
        self,
        query: str,
        k: int = 20,
        *,
        use_bm25: bool = True,
        use_dense: bool = True,
        use_rerank: bool | None = None,
        filters: dict[str, Any] | None = None,
    ) -> list[int]:
        """Return ranked `embedding_id`s. The ablation switches live here."""
        if use_rerank is None:
            use_rerank = self.settings.use_reranker
        if not (use_bm25 or use_dense):
            raise ValueError("at least one of use_bm25 / use_dense must be enabled")

        # Candidate depth is over-fetched via bm25_candidates / dense_candidates
        # so filtering and reranking have material to work with; a filter applied
        # to exactly k results returns fewer than k.
        rankings: list[list[int]] = []
        if use_bm25:
            rankings.append(self._sparse_search(query, self.settings.bm25_candidates))
        if use_dense:
            rankings.append(self._dense_search(query, self.settings.dense_candidates))

        if len(rankings) == 1:
            candidates = rankings[0]
        else:
            candidates = [
                cid for cid, _ in reciprocal_rank_fusion(rankings, k=self.settings.rrf_k)
            ]

        if filters:
            candidates = self._apply_filters(candidates, filters)

        if not use_rerank:
            return candidates[:k]

        # The rerank pool must be at least `k`, or a caller asking for k results
        # silently receives `rerank_top_n` of them. That truncation also made
        # reranking look worse than plain fusion at depth during evaluation,
        # which is a measurement artifact rather than a property of reranking.
        pool = candidates[: max(self.settings.rerank_top_n, k)]
        chunks = self.store.get_chunks_by_embedding_ids(pool)
        pairs = [(cid, chunks[cid].text) for cid in pool if cid in chunks]
        reranked = self.reranker.rerank(query, pairs, top_n=k)
        return [cid for cid, _ in reranked]

    _ALLOWED_FILTER_KEYS = frozenset({"source_type", "source_id", "topic", "doc_id"})

    def _apply_filters(self, candidates: list[int], filters: dict[str, Any]) -> list[int]:
        unknown = set(filters) - self._ALLOWED_FILTER_KEYS
        if unknown:
            # Silently ignoring an unknown filter key would return unfiltered
            # results that look filtered — worse than an error.
            raise ValueError(
                f"unknown filter key(s) {sorted(unknown)}; "
                f"allowed: {sorted(self._ALLOWED_FILTER_KEYS)}"
            )
        chunks = self.store.get_chunks_by_embedding_ids(candidates)
        doc_meta = self.store.metadata_for_documents()
        kept: list[int] = []
        for cid in candidates:
            chunk = chunks.get(cid)
            if chunk is None:
                continue
            meta = doc_meta.get(chunk.doc_id, {})
            if filters.get("doc_id") not in (None, chunk.doc_id):
                continue
            if all(
                meta.get(key) == value
                for key, value in filters.items()
                if key != "doc_id"
            ):
                kept.append(cid)
        return kept

    # -- RetrievalService protocol -----------------------------------------

    def search(
        self, query: str, k: int = 20, *, filters: dict[str, Any] | None = None
    ) -> list[Chunk]:
        ids = self.search_ids(query, k, filters=filters)
        chunks = self.store.get_chunks_by_embedding_ids(ids)
        return [chunks[i] for i in ids if i in chunks]

    def get_document(self, doc_id: str) -> Document:
        return self.store.get_document(doc_id)

    def get_span(self, doc_id: str, start: int, end: int) -> str:
        return self.store.get_span(doc_id, start, end)

    def get_raw_claim(self, raw_claim_id: str) -> RawClaim:
        return self.store.get_raw_claim(raw_claim_id)

    def neighbors_of_claim(self, node_id: str, k: int = 25) -> list[ClaimNode]:
        """Embedding blocking over claim nodes, so Phase 2 avoids O(n^2) pairs."""
        self._ensure_node_index()
        if node_id not in self._node_ids:
            raise KeyError(f"unknown node_id {node_id!r}")
        position = self._node_ids.index(node_id)
        vector = self._node_vectors[position : position + 1]
        # k+1 because the query node is its own nearest neighbour.
        _, indices = self._node_faiss.search(vector, min(k + 1, len(self._node_ids)))
        neighbour_ids = [
            self._node_ids[int(i)] for i in indices[0] if i >= 0 and int(i) != position
        ]
        by_id = {n.node_id: n for n in self.store.iter_claim_nodes()}
        return [by_id[n] for n in neighbour_ids[:k] if n in by_id]

    def _ensure_node_index(self) -> None:
        if self._node_faiss is not None:
            return
        import faiss

        path = node_index_path(self.settings)
        if not path.exists():
            raise FileNotFoundError(
                f"no claim-node index at {path}; run `veritas canonicalize` first"
            )
        self._node_faiss = faiss.read_index(str(path))
        embedding_ids = self.store.node_embedding_ids()
        self._node_ids = [
            nid for nid, _ in sorted(embedding_ids.items(), key=lambda kv: kv[1])
        ]
        self._node_vectors = np.vstack(
            [self._node_faiss.reconstruct(i) for i in range(self._node_faiss.ntotal)]
        ).astype("float32")


__all__ = ["HybridRetrievalService", "bm25_path", "node_index_path"]
