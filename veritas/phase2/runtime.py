"""Phase 2 runtime wiring.

One place that loads the frozen Phase 1 artifacts and hands Phase 2 the objects
it needs. Everything reached through here is read-only: Phase 2 consumes the
contract and never mutates Phase 1 state.
"""

from dataclasses import dataclass
from functools import cached_property
from typing import Any

import numpy as np

from veritas.config import Settings, load_settings
from veritas.contracts import ClaimGraph, ClaimNode, read_graph
from veritas.logging import get_logger
from veritas.phase2.config import Phase2Settings, load_phase2_settings
from veritas.phase2.nodeindex import NodeIndex, build_node_index
from veritas.store import CorpusStore

log = get_logger(__name__)


@dataclass
class Phase2Runtime:
    """Loaded Phase 1 artifacts plus Phase 2's derived indexes."""

    settings: Settings
    p2: Phase2Settings
    graph: ClaimGraph
    store: CorpusStore

    @classmethod
    def load(
        cls,
        *,
        fixture: bool = False,
        settings: Settings | None = None,
        p2: Phase2Settings | None = None,
    ) -> "Phase2Runtime":
        """Load the full graph, or the 50-node fixture for fast dev loops."""
        settings = settings or load_settings()
        p2 = p2 or load_phase2_settings()
        path = (
            settings.artifacts_dir / "fixtures" / "mini_graph.json"
            if fixture
            else settings.graph_path
        )
        if not path.exists():
            raise FileNotFoundError(f"no graph at {path}; run Phase 1's `make graph`")
        graph = read_graph(path)
        log.info(
            "loaded %s: %d nodes, %d sources, %d edges (contract %s)",
            path.name,
            len(graph.nodes),
            len(graph.sources),
            len(graph.edges),
            graph.contract_version,
        )
        if graph.edges:
            # Phase 2 populates edges. A graph that already has them is either a
            # Phase 2 output being re-consumed as input, or a contract breach.
            log.warning("input graph already has %d edges", len(graph.edges))
        return cls(settings=settings, p2=p2, graph=graph, store=CorpusStore(settings.corpus_db))

    def close(self) -> None:
        self.store.close()

    def __enter__(self) -> "Phase2Runtime":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # -- derived state ------------------------------------------------------

    @cached_property
    def node_index(self) -> NodeIndex:
        return build_node_index(self.graph, self.store.get_raw_claim)

    @cached_property
    def _node_ids(self) -> list[str]:
        return [n.node_id for n in self.graph.nodes]

    @cached_property
    def _node_vectors(self) -> np.ndarray[Any, Any]:
        """Embeddings of every node's canonical text.

        Recomputed rather than read from `nodes.faiss`: the persisted index has
        one row per node in the *full* graph, so it cannot serve the fixture or
        any subgraph. Embedding 1,872 short texts takes ~27s and is cached for
        the process lifetime.
        """
        from veritas.retrieval.embeddings import Embedder

        embedder = Embedder(self.settings.embedding_model, seed=self.settings.seed)
        texts = [self._embedding_text(n) for n in self.graph.nodes]
        log.info("embedding %d claim nodes", len(texts))
        return np.asarray(embedder.encode_passages(texts), dtype="float32")

    @staticmethod
    def _embedding_text(node: ClaimNode) -> str:
        """Match Phase 1's node-embedding text so similarities are comparable."""
        if not node.qualifiers:
            return node.canonical_text
        extras = " ".join(f"{k}={v}" for k, v in sorted(node.qualifiers.items()) if v)
        return f"{node.canonical_text} [{extras}]"

    @cached_property
    def _position(self) -> dict[str, int]:
        return {node_id: i for i, node_id in enumerate(self._node_ids)}

    def similarity(self, a: str, b: str) -> float:
        """Cosine similarity between two nodes (vectors are L2-normalized)."""
        va = self._node_vectors[self._position[a]]
        vb = self._node_vectors[self._position[b]]
        return float(np.dot(va, vb))

    def neighbors_of(self, node_id: str, k: int) -> list[ClaimNode]:
        """Embedding blocking, the contract's `neighbors_of_claim` semantics.

        Computed here with exact NumPy kNN rather than delegating to the
        persisted FAISS index for two reasons: it works on subgraphs and on the
        fixture, and Phase 1 documented that FAISS batch search segfaults in a
        process that has also loaded PyTorch on this platform.
        """
        from veritas.canonicalize.blocking import knn

        if not hasattr(self, "_knn_cache"):
            k_max = max(
                self.p2.knn_k, self.p2.polarity_lane_k, 50
            )
            sims, idx = knn(self._node_vectors, k_max)
            self._knn_cache = (sims, idx)
        sims, idx = self._knn_cache

        position = self._position.get(node_id)
        if position is None:
            raise KeyError(f"unknown node_id {node_id!r}")
        by_id = {n.node_id: n for n in self.graph.nodes}
        out: list[ClaimNode] = []
        for neighbour in idx[position][:k]:
            candidate = self._node_ids[int(neighbour)]
            if candidate != node_id:
                out.append(by_id[candidate])
        return out


__all__ = ["Phase2Runtime"]
