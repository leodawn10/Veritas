"""M3 evaluation: BM25 / dense / hybrid / hybrid+rerank over the gold queries.

All four configurations run through the same `search_ids` code path with
different switches, so any difference in the numbers is attributable to the
retrieval strategy rather than to four separate implementations.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path

from veritas.config import Settings
from veritas.evaluation.metrics import mean_reciprocal_rank, ndcg_at_k, recall_at_k
from veritas.logging import get_logger
from veritas.retrieval.service import HybridRetrievalService
from veritas.store import CorpusStore

log = get_logger(__name__)

CONFIGURATIONS: dict[str, dict[str, bool]] = {
    "bm25": {"use_bm25": True, "use_dense": False, "use_rerank": False},
    "dense": {"use_bm25": False, "use_dense": True, "use_rerank": False},
    "hybrid_rrf": {"use_bm25": True, "use_dense": True, "use_rerank": False},
    "hybrid_rrf_rerank": {"use_bm25": True, "use_dense": True, "use_rerank": True},
}


@dataclass
class GoldQuery:
    id: str
    topic: str
    text: str
    relevant: set[str]


@dataclass
class ConfigResult:
    name: str
    recall_at_10: float
    recall_at_50: float
    ndcg_at_10: float
    mrr: float
    queries: int
    per_query: dict[str, float] = field(default_factory=dict)


def _resolve_suffixes(suffixes: list[str], all_doc_ids: list[str]) -> set[str]:
    """Map 6-char doc keys to full doc_ids, failing loudly on drift."""
    resolved: set[str] = set()
    for suffix in suffixes:
        matches = [d for d in all_doc_ids if d.endswith(suffix)]
        if len(matches) != 1:
            raise ValueError(
                f"doc key {suffix!r} resolved to {len(matches)} documents; the gold "
                f"labels no longer match the corpus — rebuild labels or restore the corpus"
            )
        resolved.add(matches[0])
    return resolved


def load_gold_queries(path: Path, store: CorpusStore) -> list[GoldQuery]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    all_doc_ids = [d.doc_id for d in store.iter_documents()]
    queries: list[GoldQuery] = []
    for entry in payload["queries"]:
        queries.append(
            GoldQuery(
                id=entry["id"],
                topic=entry["topic"],
                text=entry["text"],
                relevant=_resolve_suffixes(entry["relevant"], all_doc_ids),
            )
        )
    return queries


def _retrieved_doc_ids(
    service: HybridRetrievalService, query: str, k: int, **switches: bool
) -> list[str]:
    """Chunk hits collapsed to document ids, first occurrence wins.

    Relevance is labeled per document, but retrieval returns chunks; several
    chunks of one document must not consume several result slots or recall would
    be flattered.
    """
    ids = service.search_ids(query, k=k, **switches)  # type: ignore[arg-type]
    chunks = service.store.get_chunks_by_embedding_ids(ids)
    ordered: list[str] = []
    for embedding_id in ids:
        chunk = chunks.get(embedding_id)
        if chunk is not None and chunk.doc_id not in ordered:
            ordered.append(chunk.doc_id)
    return ordered


def evaluate_configuration(
    service: HybridRetrievalService,
    queries: list[GoldQuery],
    name: str,
    switches: dict[str, bool],
    *,
    deep_k: int = 50,
) -> ConfigResult:
    recalls10: list[float] = []
    recalls50: list[float] = []
    ndcgs: list[float] = []
    mrrs: list[float] = []
    per_query: dict[str, float] = {}

    for query in queries:
        # Retrieve enough chunks that 50 distinct documents are reachable.
        ranked = _retrieved_doc_ids(service, query.text, k=deep_k * 4, **switches)
        recalls10.append(recall_at_k(ranked, query.relevant, 10))
        recalls50.append(recall_at_k(ranked, query.relevant, deep_k))
        ndcgs.append(ndcg_at_k(ranked, query.relevant, 10))
        mrrs.append(mean_reciprocal_rank(ranked, query.relevant))
        per_query[query.id] = round(recalls10[-1], 4)

    n = len(queries)
    return ConfigResult(
        name=name,
        recall_at_10=round(sum(recalls10) / n, 4),
        recall_at_50=round(sum(recalls50) / n, 4),
        ndcg_at_10=round(sum(ndcgs) / n, 4),
        mrr=round(sum(mrrs) / n, 4),
        queries=n,
        per_query=per_query,
    )


def run_retrieval_eval(settings: Settings) -> dict[str, object]:
    store = CorpusStore(settings.corpus_db)
    try:
        queries = load_gold_queries(settings.gold_dir / "retrieval_queries.json", store)
        service = HybridRetrievalService(store, settings)
        results = []
        for name, switches in CONFIGURATIONS.items():
            log.info("evaluating configuration %s", name)
            results.append(evaluate_configuration(service, queries, name, switches))
        return {
            "config_hash": settings.config_hash,
            "embedding_model": settings.embedding_model,
            "reranker_model": settings.reranker_model,
            "queries": len(queries),
            "corpus": store.counts(),
            "results": [
                {
                    "configuration": r.name,
                    "recall@10": r.recall_at_10,
                    "recall@50": r.recall_at_50,
                    "nDCG@10": r.ndcg_at_10,
                    "MRR": r.mrr,
                }
                for r in results
            ],
            "per_query_recall_at_10": {r.name: r.per_query for r in results},
        }
    finally:
        store.close()


__all__ = ["CONFIGURATIONS", "ConfigResult", "GoldQuery", "load_gold_queries", "run_retrieval_eval"]
