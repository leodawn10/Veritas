"""BM25 lexical retrieval.

Kept deliberately simple: lowercase, split on non-alphanumerics, no stemming and
no stopword list. Nutrition text is dense with numbers and units ("0.87", "95%",
"mg/day") that aggressive normalization destroys, and those tokens are exactly
what distinguishes "reduces risk by 10%" from "reduces risk by 40%" — the
distinction the whole system is built to preserve.
"""

import pickle
import re
from pathlib import Path

_TOKEN = re.compile(r"[a-z0-9]+(?:[.\-/][a-z0-9]+)*")


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokens, keeping internal `.`, `-`, and `/`.

    This preserves "0.87", "n-3", and "mg/day" as single tokens.
    """
    return _TOKEN.findall(text.lower())


class Bm25Index:
    """BM25 over chunk texts. `embedding_ids[i]` identifies document `i`."""

    def __init__(self, embedding_ids: list[int], corpus_tokens: list[list[str]]) -> None:
        from rank_bm25 import BM25Okapi

        if len(embedding_ids) != len(corpus_tokens):
            raise ValueError("embedding_ids and corpus_tokens must be the same length")
        self.embedding_ids = embedding_ids
        self._bm25 = BM25Okapi(corpus_tokens)

    @classmethod
    def build(cls, embedding_ids: list[int], texts: list[str]) -> "Bm25Index":
        return cls(embedding_ids, [tokenize(t) for t in texts])

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        """Return (embedding_id, score) for the top `k`, best first."""
        scores = self._bm25.get_scores(tokenize(query))
        # Ties broken by embedding_id so results are reproducible.
        ranked = sorted(
            zip(self.embedding_ids, scores, strict=True),
            key=lambda pair: (-pair[1], pair[0]),
        )
        return [(eid, float(score)) for eid, score in ranked[:k]]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as handle:
            pickle.dump({"embedding_ids": self.embedding_ids, "bm25": self._bm25}, handle)

    @classmethod
    def load(cls, path: Path) -> "Bm25Index":
        if not Path(path).exists():
            raise FileNotFoundError(f"no BM25 index at {path}; run `veritas index`")
        with Path(path).open("rb") as handle:
            payload = pickle.load(handle)
        instance = cls.__new__(cls)
        instance.embedding_ids = payload["embedding_ids"]
        instance._bm25 = payload["bm25"]
        return instance


__all__ = ["Bm25Index", "tokenize"]
