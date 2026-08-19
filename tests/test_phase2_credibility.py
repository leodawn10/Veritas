"""Source credibility and belief aggregation tests.

Two properties matter more than any individual score. First, every score must be
decomposable into named features — an unexplainable credibility number is the
thing this module was written to avoid. Second, correlated sources must not
count twice: five outlets covering one study is the failure mode that makes
naive aggregation report high confidence in whatever got the most press.
"""

from datetime import date
from typing import ClassVar

import pytest

from veritas.contracts import (
    CONTRACT_VERSION,
    ClaimEdge,
    ClaimGraph,
    ClaimNode,
    Source,
    edge_id,
    node_id,
)
from veritas.phase2.credibility import (
    FEATURE_WEIGHTS,
    SOURCE_TYPE_PRIOR,
    aggregate_belief,
    corroboration_scores,
    credibility_for_graph,
    explain_source,
    score_source,
)
from veritas.phase2.independence import (
    build_correlation_clusters,
    independence_map,
    independence_report,
)

pytestmark = pytest.mark.phase2

TODAY = date(2026, 1, 1)


def source(
    source_id: str,
    *,
    source_type: str = "peer_reviewed",
    publisher: str = "Some Journal",
    published_at: date | None = date(2020, 1, 1),
    title: str | None = None,
    metadata: dict | None = None,
) -> Source:
    return Source(
        source_id=source_id,
        uri=f"https://example.org/{source_id}",
        title=title or f"Study {source_id}",
        source_type=source_type,
        publisher=publisher,
        published_at=published_at,
        metadata=metadata or {},
    )


def node(node_id_str: str, source_ids: list[str]) -> ClaimNode:
    return ClaimNode(
        node_id=node_id_str,
        canonical_text="A claim.",
        member_raw_claim_ids=[f"rc_{node_id_str}"],
        source_ids=source_ids,
        claim_type="causal",
        qualifiers={},
        cluster_confidence=0.9,
    )


def graph(nodes: list[ClaimNode], edges: list, sources: list[Source]) -> ClaimGraph:
    return ClaimGraph(
        nodes=nodes, edges=edges, sources=sources, contract_version=CONTRACT_VERSION
    )


def edge(src: str, dst: str, relation: str, confidence: float = 1.0) -> ClaimEdge:
    return ClaimEdge(
        edge_id=edge_id(src, dst, relation),
        src_node_id=src,
        dst_node_id=dst,
        relation=relation,
        confidence=confidence,
        rationale="r",
        evidence=[],
        contradiction_type="direct_negation" if relation == "refutes" else None,
    )


class TestFeatureTransparency:
    def test_weights_sum_to_one_so_scores_stay_bounded(self):
        assert sum(FEATURE_WEIGHTS.values()) == pytest.approx(1.0)

    def test_every_feature_is_reported_with_its_contribution(self):
        features = explain_source(source("s1"), today=TODAY)
        assert set(features.explanation) == set(FEATURE_WEIGHTS)
        # The contributions must actually reconstruct the score — otherwise the
        # "explanation" is decoration rather than an account of the number.
        assert sum(features.explanation.values()) == pytest.approx(features.score)

    def test_score_is_bounded(self):
        best = source("s1", source_type="peer_reviewed", publisher="The Lancet",
                      published_at=TODAY, metadata={"cited_by_count": 100_000})
        worst = source("s2", source_type="blog", publisher="Some Blog",
                       published_at=date(1950, 1, 1))
        for s in (best, worst):
            assert 0.0 <= score_source(s, corroboration=1.0, today=TODAY) <= 1.0

    def test_ordering_follows_source_type(self):
        assert (
            SOURCE_TYPE_PRIOR["peer_reviewed"]
            > SOURCE_TYPE_PRIOR["preprint"]
            > SOURCE_TYPE_PRIOR["news"]
            > SOURCE_TYPE_PRIOR["blog"]
        )

    def test_peer_reviewed_outranks_a_blog_all_else_equal(self):
        common = {"publisher": "X", "published_at": date(2020, 1, 1)}
        journal = score_source(source("s1", source_type="peer_reviewed", **common), today=TODAY)
        blog = score_source(source("s2", source_type="blog", **common), today=TODAY)
        assert journal > blog


class TestIndividualFeatures:
    def test_citations_are_log_scaled_not_linear(self):
        def cited(n):
            return explain_source(
                source("s", metadata={"cited_by_count": n}), today=TODAY
            ).citation_score

        # Doubling citations must not double the contribution, or one review
        # dominates every aggregation it appears in.
        assert cited(200) < 2 * cited(100)
        assert cited(0) < cited(10) < cited(100)

    def test_citation_score_saturates(self):
        huge = explain_source(source("s", metadata={"cited_by_count": 10**9}), today=TODAY)
        assert huge.citation_score == pytest.approx(1.0)

    def test_malformed_citation_count_does_not_crash(self):
        features = explain_source(
            source("s", metadata={"cited_by_count": "many"}), today=TODAY
        )
        assert features.citation_score == 0.0

    def test_recency_decays_with_age(self):
        def recency(year):
            return explain_source(
                source("s", published_at=date(year, 1, 1)), today=TODAY
            ).recency_score

        assert recency(2025) > recency(2015) > recency(2000)

    def test_unknown_date_is_neutral_not_penalised(self):
        """Thin metadata is a property of the indexer, not of the source."""
        unknown = explain_source(source("s", published_at=None), today=TODAY)
        assert unknown.recency_score == 0.5

    def test_known_rigorous_venue_gets_a_bounded_bump(self):
        common = {"source_type": "peer_reviewed", "published_at": date(2020, 1, 1)}
        lancet = explain_source(source("s1", publisher="The Lancet", **common), today=TODAY)
        other = explain_source(source("s2", publisher="Journal of Things", **common), today=TODAY)
        assert lancet.venue_score > other.venue_score
        # Bounded: venue alone must not outweigh source type.
        assert lancet.score - other.score < FEATURE_WEIGHTS["source_type"]


class TestCorroboration:
    def test_self_agreement_does_not_corroborate(self):
        """One source on both ends of an edge is not two witnesses."""
        g = graph(
            [node("n1", ["s1"]), node("n2", ["s1"])],
            [edge("n1", "n2", "supports")],
            [source("s1")],
        )
        # Laplace prior only — no evidence was accumulated.
        assert corroboration_scores(g)["s1"] == pytest.approx(0.5)

    def test_cross_source_support_raises_corroboration(self):
        g = graph(
            [node("n1", ["s1"]), node("n2", ["s2"])],
            [edge("n1", "n2", "supports")],
            [source("s1"), source("s2")],
        )
        assert corroboration_scores(g)["s1"] > 0.5

    def test_being_refuted_lowers_corroboration(self):
        g = graph(
            [node("n1", ["s1"]), node("n2", ["s2"])],
            [edge("n1", "n2", "refutes")],
            [source("s1"), source("s2")],
        )
        assert corroboration_scores(g)["s1"] < 0.5

    def test_single_edge_does_not_produce_certainty(self):
        g = graph(
            [node("n1", ["s1"]), node("n2", ["s2"])],
            [edge("n1", "n2", "supports")],
            [source("s1"), source("s2")],
        )
        assert corroboration_scores(g)["s1"] < 1.0

    def test_credibility_for_graph_covers_every_source(self):
        g = graph([node("n1", ["s1"])], [], [source("s1"), source("s2")])
        assert set(credibility_for_graph(g, today=TODAY)) == {"s1", "s2"}


class TestIndependence:
    def test_same_outlet_publishing_twice_is_one_witness(self):
        sources = [
            source("s1", source_type="news", publisher="Daily Wire Service", title="A"),
            source("s2", source_type="news", publisher="Daily Wire Service", title="B"),
        ]
        mapping = independence_map(sources)
        assert mapping["s1"] == mapping["s2"]

    def test_two_trials_in_one_journal_stay_independent(self):
        """Primary literature is never merged by publisher — that would be wrong."""
        sources = [
            source("s1", source_type="peer_reviewed", publisher="The Lancet", title="Trial A"),
            source("s2", source_type="peer_reviewed", publisher="The Lancet", title="Trial B"),
        ]
        mapping = independence_map(sources)
        assert mapping["s1"] != mapping["s2"]

    def test_outlets_citing_one_study_collapse(self):
        sources = [
            source("s1", source_type="news", publisher="Outlet One", title="A",
                   metadata={"references_doi": "10.1/abc"}),
            source("s2", source_type="news", publisher="Outlet Two", title="B",
                   metadata={"references_doi": "10.1/ABC"}),
        ]
        mapping = independence_map(sources)
        assert mapping["s1"] == mapping["s2"], "DOI matching must be case-insensitive"

    def test_the_cited_paper_keeps_its_own_identity(self):
        sources = [
            source("s_paper", source_type="peer_reviewed", publisher="Lancet", title="The Trial"),
            source("s_news", source_type="news", publisher="Outlet", title="News about it",
                   metadata={"references_doi": "10.1/abc"}),
        ]
        mapping = independence_map(sources)
        assert mapping["s_paper"] != mapping["s_news"]

    def test_syndicated_headlines_collapse_across_outlets(self):
        title = "Vitamin D Supplements Fail To Prevent Bone Fractures In Large Trial"
        sources = [
            source("s1", source_type="news", publisher="Outlet One", title=title),
            source("s2", source_type="news", publisher="Outlet Two", title=title),
        ]
        assert independence_map(sources)["s1"] == independence_map(sources)["s2"]

    def test_unrelated_sources_stay_separate(self):
        sources = [
            source("s1", source_type="news", publisher="One", title="Vitamin D and fractures"),
            source("s2", source_type="news", publisher="Two", title="Coffee and heart disease"),
        ]
        mapping = independence_map(sources)
        assert mapping["s1"] != mapping["s2"]

    def test_clusters_report_why_they_merged(self):
        sources = [
            source("s1", source_type="news", publisher="Shared Outlet", title="A"),
            source("s2", source_type="news", publisher="Shared Outlet", title="B"),
        ]
        merged = [c for c in build_correlation_clusters(sources) if len(c.source_ids) > 1]
        assert merged and "same_publisher" in merged[0].reason

    def test_report_quantifies_over_counting(self):
        g = graph(
            [node("n1", ["s1"])],
            [],
            [
                source("s1", source_type="news", publisher="Shared", title="A"),
                source("s2", source_type="news", publisher="Shared", title="B"),
                source("s3", source_type="peer_reviewed", publisher="Lancet", title="C"),
            ],
        )
        report = independence_report(g)
        assert report["sources"] == 3
        assert report["effective_source_count"] == 2
        assert report["over_count_factor"] == pytest.approx(1.5)


class TestBeliefAggregation:
    NODE_SOURCES: ClassVar[dict[str, set[str]]] = {
        "n1": {"s_target"}, "n2": {"s1"}, "n3": {"s2"}, "n4": {"s3"},
    }

    def _supporting_edges(self, *others):
        return [edge(other, "n1", "supports") for other in others]

    def test_uncontested_node_is_uninformed_not_confident(self):
        result = aggregate_belief(node("n1", ["s_target"]), [], {}, self.NODE_SOURCES)
        assert result.support == 0.5
        assert "uninformed" in result.explanation

    def test_support_and_refutation_move_the_score(self):
        cred = {"s1": 0.8, "s2": 0.8}
        supported = aggregate_belief(
            node("n1", ["s_target"]), self._supporting_edges("n2"), cred, self.NODE_SOURCES
        )
        refuted = aggregate_belief(
            node("n1", ["s_target"]), [edge("n2", "n1", "refutes")], cred, self.NODE_SOURCES
        )
        assert supported.support > 0.5 > refuted.support

    def test_correlated_sources_count_once(self):
        """The headline property: three syndicated outlets are one piece of evidence."""
        cred = {"s1": 0.5, "s2": 0.5, "s3": 0.5}
        edges = self._supporting_edges("n2", "n3", "n4")
        correlated = aggregate_belief(
            node("n1", ["s_target"]), edges, cred, self.NODE_SOURCES,
            independence={"s1": "c1", "s2": "c1", "s3": "c1"},
        )
        independent = aggregate_belief(
            node("n1", ["s_target"]), edges, cred, self.NODE_SOURCES,
            independence={"s1": "c1", "s2": "c2", "s3": "c3"},
        )
        assert correlated.independent_supporting_clusters == 1
        assert independent.independent_supporting_clusters == 3
        assert correlated.supporting_weight < independent.supporting_weight

    def test_a_credible_refutation_outweighs_weak_support(self):
        """Weighting must actually change the verdict, or it is decoration."""
        cred = {"s1": 0.15, "s2": 0.15, "s3": 0.95}
        edges = [edge("n2", "n1", "supports"), edge("n3", "n1", "supports"),
                 edge("n4", "n1", "refutes")]
        weighted = aggregate_belief(node("n1", ["s_target"]), edges, cred, self.NODE_SOURCES)
        uniform = aggregate_belief(
            node("n1", ["s_target"]), edges, cred, self.NODE_SOURCES, uniform_weights=True
        )
        assert weighted.support < 0.5, "one strong refutation should win"
        assert uniform.support > 0.5, "unweighted, the two weak sources win on count"

    def test_edge_confidence_scales_contribution(self):
        cred = {"s1": 1.0}
        strong = aggregate_belief(
            node("n1", ["s_target"]), [edge("n2", "n1", "supports", 1.0)], cred, self.NODE_SOURCES
        )
        weak = aggregate_belief(
            node("n1", ["s_target"]), [edge("n2", "n1", "supports", 0.2)], cred, self.NODE_SOURCES
        )
        assert strong.supporting_weight > weak.supporting_weight

    def test_neutral_edges_are_ignored(self):
        result = aggregate_belief(
            node("n1", ["s_target"]), [edge("n2", "n1", "neutral")], {"s1": 0.9}, self.NODE_SOURCES
        )
        assert result.support == 0.5
        assert result.contributing_sources == 0

    def test_explanation_names_the_cluster_counts(self):
        result = aggregate_belief(
            node("n1", ["s_target"]), self._supporting_edges("n2"), {"s1": 0.8}, self.NODE_SOURCES
        )
        assert "supporting source cluster" in result.explanation


class TestDeterminism:
    def test_scores_are_stable_across_runs(self):
        s = source("s1", metadata={"cited_by_count": 42})
        assert score_source(s, today=TODAY) == score_source(s, today=TODAY)

    def test_clustering_is_order_independent(self):
        sources = [
            source("s1", source_type="news", publisher="Shared", title="A"),
            source("s2", source_type="news", publisher="Shared", title="B"),
            source("s3", source_type="news", publisher="Other", title="C"),
        ]
        forward = independence_map(sources)
        reverse = independence_map(list(reversed(sources)))
        assert forward == reverse


def test_node_id_helper_is_available():
    """Guards the contract import used by the fixtures above."""
    assert node_id(["rc_a"]) == node_id(["rc_a"])
