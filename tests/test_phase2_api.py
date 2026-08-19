"""API surface tests.

Skipped unless the optional `api` extra is installed:

    uv sync --extra api

The properties worth pinning are that the graph-browsing endpoints work with no
model and no API key, and that `/ask` fails loudly rather than inventing an
answer when synthesis is unavailable.
"""

import pytest

pytestmark = pytest.mark.phase2

fastapi = pytest.importorskip("fastapi", reason="install the `api` extra to run these")

from fastapi.testclient import TestClient  # noqa: E402

from veritas.phase2.api import create_app  # noqa: E402


@pytest.fixture(scope="module")
def client():
    with TestClient(create_app()) as c:
        yield c


class TestBrowsing:
    """These must work without an API key — that is the point of the viewer."""

    def test_health_reports_graph_shape(self, client):
        body = client.get("/health").json()
        assert body["status"] == "ok"
        assert body["nodes"] > 0
        assert body["contract_version"]

    def test_claims_are_listable_and_paginated(self, client):
        body = client.get("/claims", params={"limit": 5}).json()
        assert len(body["claims"]) == 5
        assert body["total"] >= 5

    def test_pagination_returns_distinct_windows(self, client):
        first = client.get("/claims", params={"limit": 3, "offset": 0}).json()["claims"]
        second = client.get("/claims", params={"limit": 3, "offset": 3}).json()["claims"]
        assert {c["node_id"] for c in first}.isdisjoint({c["node_id"] for c in second})

    def test_search_filters_results(self, client):
        body = client.get("/claims", params={"q": "vitamin", "limit": 10}).json()
        assert all("vitamin" in c["canonical_text"].lower() for c in body["claims"])

    def test_blank_filters_mean_no_filter(self):
        """Regression: the viewer returned zero claims on every page load.

        Browsers submit an unset <select> as `topic=` — an empty string, not an
        omitted parameter. Treating "" as a real filter value made the endpoint
        search for claims whose topic is literally the empty string, which
        matches nothing. The API still answered 200, so the bug looked like an
        empty corpus rather than a broken query.
        """
        with TestClient(create_app()) as client:
            unfiltered = client.get("/claims", params={"limit": 1}).json()["total"]
            blank = client.get("/claims?q=&topic=&limit=1").json()["total"]
            assert blank == unfiltered > 0

    def test_a_real_topic_still_narrows_results(self, client):
        """The fix must not turn topic filtering into a no-op."""
        every = client.get("/claims", params={"limit": 1}).json()["total"]
        topic = client.get("/topics").json()["topics"][0]["topic"]
        filtered = client.get("/claims", params={"topic": topic, "limit": 1}).json()
        assert 0 < filtered["total"] < every

    def test_listing_is_deterministic(self, client):
        a = client.get("/claims", params={"limit": 10}).json()["claims"]
        b = client.get("/claims", params={"limit": 10}).json()["claims"]
        assert [c["node_id"] for c in a] == [c["node_id"] for c in b]

    def test_topics_are_enumerated(self, client):
        topics = client.get("/topics").json()["topics"]
        assert topics and all(t["claims"] > 0 for t in topics)

    def test_claim_detail_carries_sources_and_neighbours(self, client):
        node_id = client.get("/claims", params={"limit": 1}).json()["claims"][0]["node_id"]
        body = client.get(f"/claims/{node_id}").json()
        assert body["node_id"] == node_id
        assert "sources" in body and "neighbors" in body
        # Edges are empty until M2 runs, but the field must exist so a client
        # written today keeps working when they appear.
        assert body["edges"] == []

    def test_neighbours_exclude_the_node_itself(self, client):
        node_id = client.get("/claims", params={"limit": 1}).json()["claims"][0]["node_id"]
        body = client.get(f"/claims/{node_id}", params={"neighbors": 5}).json()
        assert all(n["node_id"] != node_id for n in body["neighbors"])

    def test_source_detail_includes_the_credibility_breakdown(self, client):
        node = client.get("/claims", params={"limit": 1}).json()["claims"][0]
        body = client.get(f"/sources/{node['source_ids'][0]}").json()
        assert set(body["credibility"]["features"]) == {
            "source_type", "citations", "recency", "venue", "corroboration",
        }

    def test_unknown_ids_are_404_not_500(self, client):
        assert client.get("/claims/nope").status_code == 404
        assert client.get("/sources/nope").status_code == 404

    def test_viewer_is_served(self, client):
        response = client.get("/")
        assert response.status_code == 200
        assert "VERITAS" in response.text


class TestAsk:
    def test_empty_question_is_rejected(self, client):
        assert client.post("/ask", json={"question": "  "}).status_code == 400

    def test_missing_credentials_fail_loudly(self, client, monkeypatch):
        """A fabricated answer would be far worse than a 503."""
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        response = client.post("/ask", json={"question": "Does vitamin D help?"})
        assert response.status_code == 503
        assert "ANTHROPIC_API_KEY" in response.json()["detail"]
