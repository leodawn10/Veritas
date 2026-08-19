"""Canonical, byte-identical JSON for the handoff artifact.

`graph.json` must be reproducible: the same corpus and config must produce the
same bytes on any machine, so a diff of two runs shows real changes and nothing
else. Three things guarantee that here:

  * `sort_keys=True` — dict iteration order never leaks into the output, including
    the free-form `qualifiers`, `metadata`, and `build_metadata` bags;
  * `canonicalize_graph` — nodes, edges, and sources are sorted by ID before
    dumping (list order inside each model is already canonicalized at construction);
  * `ensure_ascii=False` with an explicit UTF-8 write — no escape-form drift for
    non-ASCII source text.

Float formatting uses Python's `repr` shortest-round-trip algorithm, which is
platform-stable; confidence values are additionally rounded to 6dp at model
construction (see `models.Confidence`).
"""

import json
from pathlib import Path
from typing import Any

from veritas.contracts.models import ClaimGraph

_INDENT = 2
_SEPARATORS = (",", ": ")


def canonicalize_graph(graph: ClaimGraph) -> ClaimGraph:
    """Return an equivalent graph with all top-level collections in sorted order."""
    return graph.model_copy(
        update={
            "nodes": sorted(graph.nodes, key=lambda n: n.node_id),
            "edges": sorted(graph.edges, key=lambda e: e.edge_id),
            "sources": sorted(graph.sources, key=lambda s: s.source_id),
        }
    )


def graph_to_json(graph: ClaimGraph) -> str:
    """Serialize a graph to canonical JSON text (trailing newline included)."""
    payload: dict[str, Any] = canonicalize_graph(graph).model_dump(mode="json")
    return (
        json.dumps(
            payload,
            sort_keys=True,
            ensure_ascii=False,
            indent=_INDENT,
            separators=_SEPARATORS,
        )
        + "\n"
    )


def write_graph(graph: ClaimGraph, path: str | Path) -> Path:
    """Write canonical JSON to `path`, creating parent directories. Returns the path."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(graph_to_json(graph), encoding="utf-8", newline="\n")
    return target


def read_graph(path: str | Path) -> ClaimGraph:
    """Load and validate a graph from disk."""
    return ClaimGraph.model_validate_json(Path(path).read_text(encoding="utf-8"))


__all__ = ["canonicalize_graph", "graph_to_json", "read_graph", "write_graph"]
