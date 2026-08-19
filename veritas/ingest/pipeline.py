"""Corpus acquisition: run the query plan, deduplicate, and persist.

Deduplication is by `source_id` (a hash of the URI), because the same paper is
routinely returned by several topic queries — a vitamin D trial matches both the
vitamin D and the mortality-flavoured sodium query. Storing it twice would
inflate the corpus count and, worse, let one document contribute two "distinct
sources" to a claim node, which is exactly the kind of fake corroboration this
system exists to prevent.
"""

import time
from dataclasses import dataclass
from datetime import UTC, datetime

from veritas.contracts import Document, Source
from veritas.ingest.europepmc import search
from veritas.ingest.loaders import record_to_document, record_to_source
from veritas.ingest.topics import build_queries
from veritas.logging import get_logger
from veritas.store import CorpusStore

log = get_logger(__name__)

# Europe PMC asks for polite request rates; this keeps a full corpus build to a
# few minutes without tripping throttling.
REQUEST_DELAY_SECONDS = 0.34


@dataclass
class IngestReport:
    queries_run: int
    records_seen: int
    duplicates_dropped: int
    sources_written: int
    documents_written: int
    by_source_type: dict[str, int]
    by_topic: dict[str, int]


# The spec calls for 200-400 documents. The low-rigor tiers have unpredictable
# yield, so the plan can overshoot; this caps the corpus rather than letting a
# lucky query day produce 600 documents and silently change every metric.
MAX_DOCUMENTS = 400


def build_corpus(
    store: CorpusStore,
    *,
    delay: float = REQUEST_DELAY_SECONDS,
    max_documents: int = MAX_DOCUMENTS,
) -> IngestReport:
    """Execute the full query plan and persist the deduplicated corpus."""
    ingested_at = datetime.now(UTC)
    sources: dict[str, Source] = {}
    documents: dict[str, Document] = {}
    by_topic: dict[str, int] = {}
    records_seen = 0
    duplicates = 0

    plan = build_queries()
    for index, (topic, tier, query, page_size, keep_quota) in enumerate(plan, start=1):
        log.info("[%d/%d] %s / %s", index, len(plan), topic, tier)
        try:
            records = search(query, page_size=page_size, topic=topic)
        except RuntimeError as exc:
            # One dead query must not abort a 50-query corpus build.
            log.error("query failed, continuing: %s", exc)
            continue

        kept = 0
        for record in records:
            # Per-(topic, tier) quota. A global cap would let early topics
            # consume the whole budget and leave the last topics unrepresented.
            if kept >= keep_quota or len(documents) >= max_documents:
                break
            records_seen += 1
            source = record_to_source(record, tier)
            if source.source_id in sources:
                duplicates += 1
                continue
            kept += 1
            document = record_to_document(record, source, ingested_at=ingested_at)
            sources[source.source_id] = source
            documents[document.doc_id] = document
            by_topic[topic] = by_topic.get(topic, 0) + 1

        time.sleep(delay)

    store.add_sources(sources.values())
    store.add_documents(documents.values())

    return IngestReport(
        queries_run=len(plan),
        records_seen=records_seen,
        duplicates_dropped=duplicates,
        sources_written=len(sources),
        documents_written=len(documents),
        by_source_type=store.source_type_counts(),
        by_topic=by_topic,
    )


__all__ = ["IngestReport", "build_corpus"]
