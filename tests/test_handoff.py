"""Handoff contract tests — what `make verify-handoff` runs.

Phase 2 runs this first. Every assertion here is something Phase 2 is entitled
to assume, checked against the artifacts actually on disk rather than against
freshly constructed objects.
"""

import json

import pytest

from veritas.config import load_settings
from veritas.contracts import (
    CONTRACT_VERSION,
    ClaimGraph,
    assert_valid_handoff,
    check_graph,
    check_span_roundtrip,
    node_id,
    read_graph,
)
from veritas.store import CorpusStore

pytestmark = pytest.mark.contract


@pytest.fixture(scope="module")
def settings():
    return load_settings()


@pytest.fixture(scope="module")
def graph(settings) -> ClaimGraph:
    if not settings.graph_path.exists():
        pytest.skip(f"no graph at {settings.graph_path}; run `make graph`")
    return read_graph(settings.graph_path)


@pytest.fixture(scope="module")
def store(settings):
    if not settings.corpus_db.exists():
        pytest.skip("no corpus; run `veritas ingest`")
    s = CorpusStore(settings.corpus_db)
    yield s
    s.close()


class TestSchemaAndVersion:
    def test_graph_parses_against_the_contract(self, graph):
        assert isinstance(graph, ClaimGraph)

    def test_contract_version_matches_this_build(self, graph):
        assert graph.contract_version == CONTRACT_VERSION

    def test_all_invariants_hold(self, graph):
        assert_valid_handoff(graph)
        assert check_graph(graph) == []


class TestPhase1Scope:
    def test_edges_are_empty(self, graph):
        # Phase 1 must not have started doing relation classification.
        assert graph.edges == []

    def test_nodes_are_populated(self, graph):
        assert len(graph.nodes) > 0

    def test_sources_are_populated(self, graph):
        assert len(graph.sources) > 0


class TestNodeIntegrity:
    def test_every_node_has_at_least_one_source(self, graph):
        assert all(node.source_ids for node in graph.nodes)

    def test_every_node_has_at_least_one_member(self, graph):
        assert all(node.member_raw_claim_ids for node in graph.nodes)

    def test_no_orphan_nodes(self, graph):
        known = {s.source_id for s in graph.sources}
        orphans = [
            n.node_id for n in graph.nodes if not set(n.source_ids).issubset(known)
        ]
        assert orphans == [], f"{len(orphans)} nodes cite sources absent from the graph"

    def test_node_ids_are_unique(self, graph):
        ids = [n.node_id for n in graph.nodes]
        assert len(ids) == len(set(ids))

    def test_node_ids_are_derivable_from_membership(self, graph):
        # Identity and content cannot have drifted apart.
        bad = [n.node_id for n in graph.nodes if n.node_id != node_id(n.member_raw_claim_ids)]
        assert bad == []

    def test_no_raw_claim_belongs_to_two_nodes(self, graph):
        seen: dict[str, str] = {}
        for node in graph.nodes:
            for member in node.member_raw_claim_ids:
                assert member not in seen, f"{member} in {seen.get(member)} and {node.node_id}"
                seen[member] = node.node_id


class TestSpanFidelityAcrossTheCorpus:
    def test_every_evidence_span_round_trips(self, store):
        """100% exact — not a sample, every span in the store."""
        rows = store.all_span_rows()
        assert rows, "no evidence spans stored; run `veritas extract`"
        violations = []
        for doc_id, start, end, text in rows:
            document_text = store.get_document_text(doc_id)
            span_text = document_text[start:end]
            if span_text != text:
                violations.append((doc_id, start, end))
        assert violations == [], f"{len(violations)} of {len(rows)} spans failed round-trip"

    def test_every_node_member_resolves_to_a_stored_claim(self, graph, store):
        # Phase 2 walks node -> member ids -> get_raw_claim -> evidence spans.
        # If any member id is unresolvable, that path is broken.
        missing = []
        for node in graph.nodes[:200]:  # bounded: this is a per-row DB lookup
            for member in node.member_raw_claim_ids:
                try:
                    store.get_raw_claim(member)
                except KeyError:
                    missing.append(member)
        assert missing == []

    def test_claim_evidence_spans_verify_via_the_service_path(self, graph, store):
        node = graph.nodes[0]
        claim = store.get_raw_claim(node.member_raw_claim_ids[0])
        for span in claim.evidence:
            assert check_span_roundtrip(span, store.get_document_text(span.doc_id)) == []
            assert store.get_span(span.doc_id, span.start_char, span.end_char) == span.text


class TestFixture:
    def test_mini_graph_exists_and_is_valid(self, settings):
        path = settings.artifacts_dir / "fixtures" / "mini_graph.json"
        if not path.exists():
            pytest.skip("fixture not built; run `make fixture`")
        mini = read_graph(path)
        assert_valid_handoff(mini)
        assert len(mini.nodes) <= 50
        assert mini.edges == []
        assert mini.contract_version == CONTRACT_VERSION

    def test_fixture_is_self_contained(self, settings):
        """Phase 2 must be able to use it with no database."""
        path = settings.artifacts_dir / "fixtures" / "mini_graph.json"
        if not path.exists():
            pytest.skip("fixture not built")
        mini = read_graph(path)
        known = {s.source_id for s in mini.sources}
        assert all(set(n.source_ids).issubset(known) for n in mini.nodes)


class TestDeterminism:
    def test_graph_reserializes_byte_identically(self, settings, graph):
        from veritas.contracts import graph_to_json

        on_disk = settings.graph_path.read_text(encoding="utf-8")
        assert graph_to_json(graph) == on_disk, "graph.json is not canonical"

    def test_two_independent_builds_are_byte_identical(self, settings, store):
        """Regression test: a wall-clock `built_at` in build_metadata once broke this.

        Re-serializing a loaded graph is not enough — that would pass even with a
        timestamp baked in. This rebuilds the graph twice from the store and
        compares the bytes, which is the guarantee actually promised.
        """
        from veritas.contracts import graph_to_json
        from veritas.graph.build import build_claim_graph

        first = graph_to_json(build_claim_graph(store, settings))
        second = graph_to_json(build_claim_graph(store, settings))
        assert first == second, "two builds of the same corpus differ"

    def test_build_metadata_contains_no_wall_clock_time(self, graph):
        assert "built_at" not in graph.build_metadata
        assert graph.build_metadata.get("corpus_ingested_at")


class TestBuildMetadata:
    def test_config_hash_is_recorded(self, graph):
        # Every reported metric must be traceable to the run that produced it.
        assert graph.build_metadata.get("config_hash")

    def test_counts_are_recorded_and_consistent(self, graph):
        counts = graph.build_metadata.get("counts", {})
        assert counts.get("nodes") == len(graph.nodes)
        assert counts.get("edges") == 0

    def test_model_names_are_recorded(self, graph):
        assert graph.build_metadata.get("embedding_model")


class TestGoldSetsArePresent:
    @pytest.mark.parametrize(
        "name,key,expected",
        [
            ("retrieval_queries.json", "queries", 60),
            ("clustering_pairs.json", "pairs", 300),
        ],
    )
    def test_gold_set_size(self, settings, name, key, expected):
        path = settings.gold_dir / name
        assert path.exists(), f"missing gold set {name}"
        payload = json.loads(path.read_text(encoding="utf-8"))
        assert len(payload[key]) == expected

    def test_extraction_gold_has_40_documents(self, settings):
        path = settings.gold_dir / "extraction_gold.json"
        assert path.exists()
        payload = json.loads(path.read_text(encoding="utf-8"))
        assert len(payload["documents"]) == 40
