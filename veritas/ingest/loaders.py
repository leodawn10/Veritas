"""Turn Europe PMC records into contract `Source` and `Document` objects.

The document text is assembled as `TITLE\\n\\nABSTRACT` and then never touched
again. That concatenation is the *only* transform applied, it is applied once,
and it happens before any ID is computed — so the offsets stored in the graph
index into exactly the bytes on disk.
"""

from datetime import UTC, date, datetime

from veritas.contracts import Document, Source, document_id, source_id
from veritas.contracts.enums import SourceType
from veritas.ingest.europepmc import Record
from veritas.ingest.topics import TIER_TO_SOURCE_TYPE

# Publication types that mark a document as lower-rigor regardless of the tier
# query that found it. Europe PMC sometimes returns a comment under a review
# filter, and the source_type must reflect what the document actually is.
_COMMENTARY_TYPES = {"editorial", "letter", "comment", "news"}


def _resolve_source_type(record: Record, tier: str) -> SourceType:
    """Prefer the record's own publication type over the query that found it."""
    lowered = {p.lower() for p in record.pub_types}
    if record.source == "PPR":
        return "preprint"
    if "news" in lowered:
        return "news"
    if lowered & _COMMENTARY_TYPES:
        return "other"
    mapped = TIER_TO_SOURCE_TYPE.get(tier, "other")
    return mapped  # type: ignore[return-value]


def _published_at(record: Record) -> date | None:
    # Europe PMC gives year granularity reliably; month/day are frequently
    # absent. January 1 would be a fabricated precision, so the year is anchored
    # explicitly and the metadata records that only the year was known.
    if record.year is None:
        return None
    return date(record.year, 1, 1)


def record_to_source(record: Record, tier: str) -> Source:
    """Build a `Source`, carrying every credibility feature Phase 2 might want."""
    source_type = _resolve_source_type(record, tier)
    return Source(
        source_id=source_id(record.uri),
        uri=record.uri,
        title=record.title,
        publisher=record.journal,
        published_at=_published_at(record),
        source_type=source_type,
        metadata={
            "ext_id": record.ext_id,
            "europepmc_source": record.source,
            "doi": record.doi,
            "pub_types": list(record.pub_types),
            "cited_by_count": record.cited_by,
            "is_open_access": record.is_open_access,
            "topic": record.query_topic,
            "ingest_tier": tier,
            "date_precision": "year" if record.year else "unknown",
        },
    )


def record_to_document(
    record: Record, source: Source, ingested_at: datetime | None = None
) -> Document:
    """Build a `Document` whose text is title + blank line + verbatim abstract."""
    text = f"{record.title}\n\n{record.abstract}"
    return Document(
        doc_id=document_id(source.source_id, text),
        source_id=source.source_id,
        text=text,
        ingested_at=ingested_at or datetime.now(UTC),
    )


__all__ = ["record_to_document", "record_to_source"]
