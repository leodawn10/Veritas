"""Append-only JSONL trace of every LLM call: tokens, latency, cost, cache status.

Per-document cost and latency are reported metrics for Phase 1, so they have to
come from a record of what actually happened rather than an estimate.
"""

import json
import os
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path


@dataclass(frozen=True)
class TraceRecord:
    ts: str
    stage: str
    model: str
    prompt_sha: str
    cache_hit: bool
    input_tokens: int
    output_tokens: int
    cache_creation_tokens: int
    cache_read_tokens: int
    latency_ms: float
    cost_usd: float | None
    stop_reason: str | None
    served_by_model: str | None = None
    error: str | None = None


class JsonlTracer:
    """Appends one JSON object per call. Opened per-write so a crash cannot lose buffered lines."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)

    def record(self, record: TraceRecord) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(asdict(record), sort_keys=True, ensure_ascii=False)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
            handle.flush()
            os.fsync(handle.fileno())

    @staticmethod
    def now() -> str:
        return datetime.now(UTC).isoformat()


def summarize(path: Path) -> dict[str, float | int]:
    """Aggregate a trace file: call count, cache hit rate, total cost, total latency."""
    calls = 0
    hits = 0
    total_cost = 0.0
    total_latency = 0.0
    unpriced = 0
    if not Path(path).exists():
        return {"calls": 0, "cache_hits": 0, "total_cost_usd": 0.0, "total_latency_ms": 0.0}
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            calls += 1
            hits += bool(row.get("cache_hit"))
            cost = row.get("cost_usd")
            if cost is None:
                unpriced += 1
            else:
                total_cost += float(cost)
            total_latency += float(row.get("latency_ms") or 0.0)
    return {
        "calls": calls,
        "cache_hits": hits,
        "unpriced_calls": unpriced,
        "total_cost_usd": round(total_cost, 6),
        "total_latency_ms": round(total_latency, 2),
    }


__all__ = ["JsonlTracer", "TraceRecord", "summarize"]
