"""Reciprocal rank fusion and cross-encoder reranking.

RRF is used rather than score normalization because BM25 scores and cosine
similarities are on incomparable scales; any min-max or z-score normalization
makes fusion depend on the score distribution of the particular query, which is
both unstable and hard to reason about. RRF only uses ranks.
"""

from typing import Any

from veritas.logging import get_logger

log = get_logger(__name__)


def reciprocal_rank_fusion(
    rankings: list[list[int]], *, k: int = 60, top_n: int | None = None
) -> list[tuple[int, float]]:
    """Fuse ranked id lists. Score is sum over lists of 1 / (k + rank), rank 1-based.

    `k` damps the influence of top ranks; 60 is the standard value from the
    original RRF paper and is exposed as `Settings.rrf_k`.
    """
    scores: dict[int, float] = {}
    for ranking in rankings:
        for position, item_id in enumerate(ranking, start=1):
            scores[item_id] = scores.get(item_id, 0.0) + 1.0 / (k + position)
    # Ties broken by id for reproducibility.
    fused = sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))
    return fused[:top_n] if top_n is not None else fused


class CrossEncoderReranker:
    """Cross-encoder reranking. Loads lazily so the model is only fetched when used."""

    def __init__(self, model_name: str, *, seed: int = 0) -> None:
        self.model_name = model_name
        self._seed = seed
        self._model: Any = None

    @property
    def model(self) -> Any:
        if self._model is None:
            import torch
            from sentence_transformers import CrossEncoder

            torch.manual_seed(self._seed)
            log.info("loading reranker %s", self.model_name)
            self._model = CrossEncoder(self.model_name)
        return self._model

    def rerank(
        self, query: str, candidates: list[tuple[int, str]], *, top_n: int | None = None
    ) -> list[tuple[int, float]]:
        """Score (id, text) candidates against the query; return best first."""
        if not candidates:
            return []
        pairs = [[query, text] for _, text in candidates]
        scores = self.model.predict(pairs, show_progress_bar=False)
        ranked = sorted(
            ((cid, float(score)) for (cid, _), score in zip(candidates, scores, strict=True)),
            key=lambda pair: (-pair[1], pair[0]),
        )
        return ranked[:top_n] if top_n is not None else ranked


__all__ = ["CrossEncoderReranker", "reciprocal_rank_fusion"]
