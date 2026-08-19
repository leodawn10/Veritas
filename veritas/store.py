"""SQLite persistence for sources, documents, chunks, and raw claims.

Documents are stored verbatim: `text` goes in as a BLOB-equivalent TEXT column
with no normalization on write or read, because every character offset in the
graph indexes into it.

The schema keeps `EvidenceSpan`s in their own table rather than as JSON on the
claim row, so span fidelity can be checked with a single SQL join across the
whole corpus instead of by deserializing every claim.
"""

import json
import sqlite3
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from veritas.contracts import (
    Chunk,
    ClaimNode,
    Document,
    EvidenceSpan,
    RawClaim,
    Source,
)

SCHEMA = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS sources (
    source_id     TEXT PRIMARY KEY,
    uri           TEXT NOT NULL UNIQUE,
    title         TEXT NOT NULL,
    publisher     TEXT,
    published_at  TEXT,
    source_type   TEXT NOT NULL,
    metadata_json TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS documents (
    doc_id      TEXT PRIMARY KEY,
    source_id   TEXT NOT NULL REFERENCES sources(source_id),
    text        TEXT NOT NULL,
    ingested_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_documents_source ON documents(source_id);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id     TEXT PRIMARY KEY,
    doc_id       TEXT NOT NULL REFERENCES documents(doc_id),
    text         TEXT NOT NULL,
    start_char   INTEGER NOT NULL,
    end_char     INTEGER NOT NULL,
    embedding_id INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_id);
CREATE UNIQUE INDEX IF NOT EXISTS idx_chunks_embedding ON chunks(embedding_id);

CREATE TABLE IF NOT EXISTS raw_claims (
    raw_claim_id          TEXT PRIMARY KEY,
    doc_id                TEXT NOT NULL REFERENCES documents(doc_id),
    source_id             TEXT NOT NULL REFERENCES sources(source_id),
    text                  TEXT NOT NULL,
    claim_type            TEXT NOT NULL,
    polarity              TEXT NOT NULL,
    qualifiers_json       TEXT NOT NULL DEFAULT '{}',
    extraction_confidence REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_claims_doc ON raw_claims(doc_id);

CREATE TABLE IF NOT EXISTS evidence_spans (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    raw_claim_id TEXT NOT NULL REFERENCES raw_claims(raw_claim_id) ON DELETE CASCADE,
    doc_id       TEXT NOT NULL,
    start_char   INTEGER NOT NULL,
    end_char     INTEGER NOT NULL,
    text         TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_spans_claim ON evidence_spans(raw_claim_id);

CREATE TABLE IF NOT EXISTS claim_nodes (
    node_id            TEXT PRIMARY KEY,
    canonical_text     TEXT NOT NULL,
    members_json       TEXT NOT NULL,
    source_ids_json    TEXT NOT NULL,
    claim_type         TEXT NOT NULL,
    qualifiers_json    TEXT NOT NULL DEFAULT '{}',
    cluster_confidence REAL NOT NULL,
    embedding_id       INTEGER
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_nodes_embedding
    ON claim_nodes(embedding_id) WHERE embedding_id IS NOT NULL;
"""


def _iso_or_none(value: date | None) -> str | None:
    return value.isoformat() if value is not None else None


class CorpusStore:
    """Typed repository over the SQLite corpus. All reads return contract models."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.path)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(SCHEMA)
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "CorpusStore":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        try:
            yield self._conn
            self._conn.commit()
        except Exception:
            self._conn.rollback()
            raise

    # -- writes -------------------------------------------------------------

    def add_sources(self, sources: Iterable[Source]) -> int:
        rows = [
            (
                s.source_id,
                s.uri,
                s.title,
                s.publisher,
                _iso_or_none(s.published_at),
                s.source_type,
                json.dumps(s.metadata, sort_keys=True, ensure_ascii=False),
            )
            for s in sources
        ]
        with self.transaction() as conn:
            conn.executemany(
                "INSERT OR REPLACE INTO sources "
                "(source_id, uri, title, publisher, published_at, source_type, metadata_json) "
                "VALUES (?,?,?,?,?,?,?)",
                rows,
            )
        return len(rows)

    def add_documents(self, documents: Iterable[Document]) -> int:
        rows = [(d.doc_id, d.source_id, d.text, d.ingested_at.isoformat()) for d in documents]
        with self.transaction() as conn:
            conn.executemany(
                "INSERT OR REPLACE INTO documents (doc_id, source_id, text, ingested_at) "
                "VALUES (?,?,?,?)",
                rows,
            )
        return len(rows)

    def add_chunks(self, chunks: Iterable[Chunk]) -> int:
        rows = [
            (c.chunk_id, c.doc_id, c.text, c.start_char, c.end_char, c.embedding_id)
            for c in chunks
        ]
        with self.transaction() as conn:
            conn.execute("DELETE FROM chunks")
            conn.executemany(
                "INSERT INTO chunks (chunk_id, doc_id, text, start_char, end_char, embedding_id) "
                "VALUES (?,?,?,?,?,?)",
                rows,
            )
        return len(rows)

    def add_raw_claims(self, claims: Iterable[RawClaim]) -> int:
        claims = list(claims)
        claim_rows = [
            (
                c.raw_claim_id,
                c.doc_id,
                c.source_id,
                c.text,
                c.claim_type,
                c.polarity,
                json.dumps(c.qualifiers, sort_keys=True, ensure_ascii=False),
                c.extraction_confidence,
            )
            for c in claims
        ]
        span_rows = [
            (c.raw_claim_id, s.doc_id, s.start_char, s.end_char, s.text)
            for c in claims
            for s in c.evidence
        ]
        with self.transaction() as conn:
            conn.execute("DELETE FROM evidence_spans")
            conn.execute("DELETE FROM raw_claims")
            conn.executemany(
                "INSERT INTO raw_claims (raw_claim_id, doc_id, source_id, text, claim_type, "
                "polarity, qualifiers_json, extraction_confidence) VALUES (?,?,?,?,?,?,?,?)",
                claim_rows,
            )
            conn.executemany(
                "INSERT INTO evidence_spans (raw_claim_id, doc_id, start_char, end_char, text) "
                "VALUES (?,?,?,?,?)",
                span_rows,
            )
        return len(claim_rows)

    def add_claim_nodes(self, nodes: Iterable[ClaimNode], embedding_ids: dict[str, int]) -> int:
        rows = [
            (
                n.node_id,
                n.canonical_text,
                json.dumps(n.member_raw_claim_ids),
                json.dumps(n.source_ids),
                n.claim_type,
                json.dumps(n.qualifiers, sort_keys=True, ensure_ascii=False),
                n.cluster_confidence,
                embedding_ids.get(n.node_id),
            )
            for n in nodes
        ]
        with self.transaction() as conn:
            conn.execute("DELETE FROM claim_nodes")
            conn.executemany(
                "INSERT INTO claim_nodes (node_id, canonical_text, members_json, source_ids_json, "
                "claim_type, qualifiers_json, cluster_confidence, embedding_id) "
                "VALUES (?,?,?,?,?,?,?,?)",
                rows,
            )
        return len(rows)

    # -- reads --------------------------------------------------------------

    @staticmethod
    def _source(row: sqlite3.Row) -> Source:
        published = row["published_at"]
        return Source(
            source_id=row["source_id"],
            uri=row["uri"],
            title=row["title"],
            publisher=row["publisher"],
            published_at=date.fromisoformat(published) if published else None,
            source_type=row["source_type"],
            metadata=json.loads(row["metadata_json"]),
        )

    @staticmethod
    def _document(row: sqlite3.Row) -> Document:
        return Document(
            doc_id=row["doc_id"],
            source_id=row["source_id"],
            text=row["text"],
            ingested_at=datetime.fromisoformat(row["ingested_at"]).astimezone(UTC),
        )

    @staticmethod
    def _chunk(row: sqlite3.Row) -> Chunk:
        return Chunk(
            chunk_id=row["chunk_id"],
            doc_id=row["doc_id"],
            text=row["text"],
            start_char=row["start_char"],
            end_char=row["end_char"],
            embedding_id=row["embedding_id"],
        )

    def get_document(self, doc_id: str) -> Document:
        row = self._conn.execute(
            "SELECT * FROM documents WHERE doc_id = ?", (doc_id,)
        ).fetchone()
        if row is None:
            raise KeyError(f"unknown doc_id {doc_id!r}")
        return self._document(row)

    def get_document_text(self, doc_id: str) -> str:
        row = self._conn.execute(
            "SELECT text FROM documents WHERE doc_id = ?", (doc_id,)
        ).fetchone()
        if row is None:
            raise KeyError(f"unknown doc_id {doc_id!r}")
        text: str = row["text"]
        return text

    def get_span(self, doc_id: str, start: int, end: int) -> str:
        text = self.get_document_text(doc_id)
        if start < 0 or end > len(text) or end < start:
            raise IndexError(
                f"span [{start}:{end}] out of range for doc {doc_id!r} of length {len(text)}"
            )
        return text[start:end]

    def iter_documents(self) -> Iterator[Document]:
        for row in self._conn.execute("SELECT * FROM documents ORDER BY doc_id"):
            yield self._document(row)

    def iter_sources(self) -> Iterator[Source]:
        for row in self._conn.execute("SELECT * FROM sources ORDER BY source_id"):
            yield self._source(row)

    def get_source(self, source_id: str) -> Source:
        row = self._conn.execute(
            "SELECT * FROM sources WHERE source_id = ?", (source_id,)
        ).fetchone()
        if row is None:
            raise KeyError(f"unknown source_id {source_id!r}")
        return self._source(row)

    def iter_chunks(self) -> Iterator[Chunk]:
        for row in self._conn.execute("SELECT * FROM chunks ORDER BY embedding_id"):
            yield self._chunk(row)

    def get_chunks_by_embedding_ids(self, embedding_ids: list[int]) -> dict[int, Chunk]:
        if not embedding_ids:
            return {}
        placeholders = ",".join("?" for _ in embedding_ids)
        rows = self._conn.execute(
            f"SELECT * FROM chunks WHERE embedding_id IN ({placeholders})", embedding_ids
        )
        return {row["embedding_id"]: self._chunk(row) for row in rows}

    def _spans_for(self, raw_claim_id: str) -> list[EvidenceSpan]:
        rows = self._conn.execute(
            "SELECT doc_id, start_char, end_char, text FROM evidence_spans "
            "WHERE raw_claim_id = ? ORDER BY start_char, end_char",
            (raw_claim_id,),
        )
        return [
            EvidenceSpan(
                doc_id=r["doc_id"],
                start_char=r["start_char"],
                end_char=r["end_char"],
                text=r["text"],
            )
            for r in rows
        ]

    def _raw_claim(self, row: sqlite3.Row) -> RawClaim:
        return RawClaim(
            raw_claim_id=row["raw_claim_id"],
            doc_id=row["doc_id"],
            source_id=row["source_id"],
            text=row["text"],
            evidence=self._spans_for(row["raw_claim_id"]),
            claim_type=row["claim_type"],
            polarity=row["polarity"],
            qualifiers=json.loads(row["qualifiers_json"]),
            extraction_confidence=row["extraction_confidence"],
        )

    def get_raw_claim(self, raw_claim_id: str) -> RawClaim:
        row = self._conn.execute(
            "SELECT * FROM raw_claims WHERE raw_claim_id = ?", (raw_claim_id,)
        ).fetchone()
        if row is None:
            raise KeyError(f"unknown raw_claim_id {raw_claim_id!r}")
        return self._raw_claim(row)

    def iter_raw_claims(self) -> Iterator[RawClaim]:
        for row in self._conn.execute("SELECT * FROM raw_claims ORDER BY raw_claim_id"):
            yield self._raw_claim(row)

    def iter_claim_nodes(self) -> Iterator[ClaimNode]:
        for row in self._conn.execute("SELECT * FROM claim_nodes ORDER BY node_id"):
            yield ClaimNode(
                node_id=row["node_id"],
                canonical_text=row["canonical_text"],
                member_raw_claim_ids=json.loads(row["members_json"]),
                source_ids=json.loads(row["source_ids_json"]),
                claim_type=row["claim_type"],
                qualifiers=json.loads(row["qualifiers_json"]),
                cluster_confidence=row["cluster_confidence"],
            )

    def node_embedding_ids(self) -> dict[str, int]:
        rows = self._conn.execute(
            "SELECT node_id, embedding_id FROM claim_nodes WHERE embedding_id IS NOT NULL"
        )
        return {r["node_id"]: r["embedding_id"] for r in rows}

    def counts(self) -> dict[str, int]:
        tables = ["sources", "documents", "chunks", "raw_claims", "evidence_spans", "claim_nodes"]
        out: dict[str, int] = {}
        for table in tables:
            row = self._conn.execute(f"SELECT COUNT(*) AS n FROM {table}").fetchone()
            out[table] = int(row["n"])
        return out

    def source_type_counts(self) -> dict[str, int]:
        rows = self._conn.execute(
            "SELECT source_type, COUNT(*) AS n FROM sources GROUP BY source_type ORDER BY n DESC"
        )
        return {r["source_type"]: int(r["n"]) for r in rows}

    def all_span_rows(self) -> list[tuple[str, int, int, str]]:
        """Every evidence span as a raw tuple, for corpus-wide fidelity checking."""
        rows = self._conn.execute(
            "SELECT doc_id, start_char, end_char, text FROM evidence_spans"
        )
        return [(r["doc_id"], r["start_char"], r["end_char"], r["text"]) for r in rows]

    def metadata_for_documents(self) -> dict[str, dict[str, Any]]:
        """doc_id -> its source's metadata + source_type, for retrieval filters."""
        rows = self._conn.execute(
            "SELECT d.doc_id, s.source_type, s.metadata_json, s.source_id "
            "FROM documents d JOIN sources s ON d.source_id = s.source_id"
        )
        return {
            r["doc_id"]: {
                "source_type": r["source_type"],
                "source_id": r["source_id"],
                **json.loads(r["metadata_json"]),
            }
            for r in rows
        }


__all__ = ["SCHEMA", "CorpusStore"]
