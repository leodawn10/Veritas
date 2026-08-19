"""Dense embeddings via sentence-transformers, and the FAISS flat index.

The index is `IndexFlatIP` over L2-normalized vectors, which makes inner product
equal cosine similarity. Flat (exhaustive) is deliberate: at corpus scale the
speed of an approximate index buys nothing, and an approximate index would make
results depend on build-time clustering — i.e. non-deterministic. Determinism
outranks latency here.

Row `i` of the index is the chunk with `embedding_id == i`. That coupling is the
only thing linking a vector back to text, so it is asserted on load.
"""

from pathlib import Path
from typing import Any

import numpy as np

from veritas.logging import get_logger

log = get_logger(__name__)

# bge models are trained with an asymmetric query instruction; omitting it on
# queries measurably degrades retrieval.
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Embedder:
    """Lazy wrapper around a sentence-transformers model."""

    def __init__(self, model_name: str, *, seed: int = 0) -> None:
        self.model_name = model_name
        self._seed = seed
        self._model: Any = None

    @property
    def model(self) -> Any:
        if self._model is None:
            import torch
            from sentence_transformers import SentenceTransformer

            torch.manual_seed(self._seed)
            log.info("loading embedding model %s", self.model_name)
            self._model = SentenceTransformer(self.model_name)
            self._model.eval()
        return self._model

    @property
    def dimension(self) -> int:
        dim: int = self.model.get_sentence_embedding_dimension()
        return dim

    def encode_passages(self, texts: list[str], *, batch_size: int = 32) -> np.ndarray[Any, Any]:
        vectors = self.model.encode(
            texts,
            batch_size=batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype="float32")

    def encode_queries(self, texts: list[str], *, batch_size: int = 32) -> np.ndarray[Any, Any]:
        prefixed = [BGE_QUERY_PREFIX + t for t in texts]
        return self.encode_passages(prefixed, batch_size=batch_size)


def build_faiss_index(vectors: np.ndarray[Any, Any], path: Path) -> None:
    """Write a flat inner-product index. Row order is preserved as embedding_id."""
    import faiss

    if vectors.ndim != 2:
        raise ValueError(f"expected a 2-D array of vectors, got shape {vectors.shape}")
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    path.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(path))
    log.info("wrote FAISS index: %d vectors, dim %d -> %s", index.ntotal, vectors.shape[1], path)


def load_faiss_index(path: Path, *, expected_rows: int | None = None) -> Any:
    import faiss

    if not Path(path).exists():
        raise FileNotFoundError(f"no FAISS index at {path}; run `veritas index`")
    index = faiss.read_index(str(path))
    if expected_rows is not None and index.ntotal != expected_rows:
        # A row-count mismatch means embedding_id no longer identifies the right
        # chunk, which would silently return the wrong text for every query.
        raise ValueError(
            f"FAISS index has {index.ntotal} rows but the store has {expected_rows} "
            f"chunks — index and corpus are out of sync; re-run `veritas index`"
        )
    return index


__all__ = ["BGE_QUERY_PREFIX", "Embedder", "build_faiss_index", "load_faiss_index"]
