"""Blocking-layer tests.

The blocker's job is recall: it decides which pairs the classifier will ever
see, so anything it drops is invisible to the rest of Phase 2 forever. These
tests are about what must *not* be dropped.
"""


import pytest

from veritas.contracts import (
    CONTRACT_VERSION,
    ClaimGraph,
    ClaimNode,
    EvidenceSpan,
    RawClaim,
    Source,
    node_id,
)
from veritas.phase2.candidates import (
    CandidateGenerator,
    CandidatePair,
    exhaustive_pairs,
    qualifiers_conflict,
)
from veritas.phase2.config import Phase2Settings
from veritas.phase2.nodeindex import (
    build_node_index,
    is_fragment,
    numbers_in,
    salient_terms,
)

pytestmark = pytest.mark.phase2


def _source(sid: str, topic: str) -> Source:
    return Source(
        source_id=sid,
        uri=f"https://example.org/{sid}",
        title=f"Title {sid}",
        publisher="J",
        source_type="peer_reviewed",
        metadata={"topic": topic},
    )


def _claim(rid: str, text: str, polarity: str, qualifiers: dict | None = None) -> RawClaim:
    return RawClaim(
        raw_claim_id=rid,
        doc_id="doc_1",
        source_id="src_a",
        text=text,
        evidence=[EvidenceSpan(doc_id="doc_1", start_char=0, end_char=len(text), text=text)],
        claim_type="causal",
        polarity=polarity,
        qualifiers=qualifiers or {},
        extraction_confidence=0.9,
    )


def _node(members: list[str], text: str, sids: list[str], quals: dict | None = None) -> ClaimNode:
    return ClaimNode(
        node_id=node_id(members),
        canonical_text=text,
        member_raw_claim_ids=members,
        source_ids=sids,
        claim_type="causal",
        qualifiers=quals or {},
        cluster_confidence=0.9,
    )


@pytest.fixture
def world():
    """A tiny graph with the shapes that matter, plus a fake get_raw_claim."""
    claims = {
        "rc_affirm": _claim(
            "rc_affirm",
            "Vitamin D supplementation reduces hip fracture risk in older adults.",
            "affirm",
            {"population": "older adults", "effect_size": "10%"},
        ),
        "rc_negate": _claim(
            "rc_negate",
            "Vitamin D supplementation does not reduce hip fracture risk in older adults.",
            "negate",
            {"population": "older adults"},
        ),
        "rc_child": _claim(
            "rc_child",
            "Vitamin D supplementation reduces hip fracture risk in children.",
            "affirm",
            {"population": "children", "effect_size": "10%"},
        ),
        "rc_big": _claim(
            "rc_big",
            "Vitamin D supplementation reduces hip fracture risk in older adults.",
            "affirm",
            {"population": "older adults", "effect_size": "40%"},
        ),
        "rc_far": _claim(
            "rc_far",
            "Coffee consumption is associated with lower all-cause mortality in adults.",
            "affirm",
            {},
        ),
        "rc_frag": _claim("rc_frag", "p = 0.026) and LDL-cholesterol (-0.4", "affirm", {}),
    }
    nodes = [
        _node(["rc_affirm"], claims["rc_affirm"].text, ["src_a"], claims["rc_affirm"].qualifiers),
        _node(["rc_negate"], claims["rc_negate"].text, ["src_b"], claims["rc_negate"].qualifiers),
        _node(["rc_child"], claims["rc_child"].text, ["src_c"], claims["rc_child"].qualifiers),
        _node(["rc_big"], claims["rc_big"].text, ["src_d"], claims["rc_big"].qualifiers),
        _node(["rc_far"], claims["rc_far"].text, ["src_e"], {}),
        _node(["rc_frag"], claims["rc_frag"].text, ["src_f"], {}),
    ]
    graph = ClaimGraph(
        contract_version=CONTRACT_VERSION,
        nodes=nodes,
        edges=[],
        sources=[
            _source("src_a", "vitamin_d"),
            _source("src_b", "vitamin_d"),
            _source("src_c", "vitamin_d"),
            _source("src_d", "vitamin_d"),
            _source("src_e", "coffee"),
            _source("src_f", "vitamin_d"),
        ],
    )
    index = build_node_index(graph, lambda rid: claims[rid])
    ids = {n.member_raw_claim_ids[0]: n.node_id for n in nodes}
    return graph, index, nodes, ids


def _all_neighbors(nodes):
    """Neighbour function that returns everything — isolates lane logic from kNN."""

    def fn(node_id_: str, k: int):
        return [n for n in nodes if n.node_id != node_id_][:k]

    return fn


class TestNodeFacts:
    def test_polarity_is_resolved_from_member_raw_claims(self, world):
        _, index, _, ids = world
        assert index[ids["rc_affirm"]].polarity == "affirm"
        assert index[ids["rc_negate"]].polarity == "negate"
        negate_nodes = [f for f in index.facts.values() if f.polarity == "negate"]
        assert len(negate_nodes) == 1
        assert "does not reduce" in negate_nodes[0].text

    def test_topic_is_resolved_from_source_metadata(self, world):
        _, index, _, _ = world
        topics = {f.topic for f in index.facts.values()}
        assert topics == {"vitamin_d", "coffee"}

    def test_fragments_are_flagged(self, world):
        _, index, _, _ = world
        frags = [f for f in index.facts.values() if f.is_fragment]
        assert len(frags) == 1
        assert frags[0].text.startswith("p = 0.026")

    def test_counts_are_reported(self, world):
        _, index, _, _ = world
        counts = index.counts()
        assert counts["nodes"] == 6
        assert counts["negate"] == 1
        assert counts["fragments"] == 1


class TestFragmentDetection:
    @pytest.mark.parametrize(
        "text",
        [
            "p = 0.026) and LDL-cholesterol (-0.4 mmol/L (95% CI - 0.6 to - 0.",
            "95% CI 0.79-1.08).",
            "and the promotion of adipocyte browning by Carnosic acid",
            "one county.",
        ],
    )
    def test_fragments(self, text):
        assert is_fragment(text)

    @pytest.mark.parametrize(
        "text",
        [
            "Vitamin D supplementation reduces hip fracture risk in older adults.",
            "Sodium reduction was associated with lower systolic blood pressure.",
        ],
    )
    def test_well_formed_claims(self, text):
        assert not is_fragment(text)


class TestQualifierConflict:
    def test_numeric_disagreement_conflicts(self):
        assert qualifiers_conflict({"effect_size": "10%"}, {"effect_size": "40%"}) == "effect_size"

    def test_population_mismatch_conflicts(self):
        assert (
            qualifiers_conflict({"population": "adults"}, {"population": "children"})
            == "population"
        )

    def test_omission_on_one_side_is_not_a_conflict(self):
        assert qualifiers_conflict({"population": "adults"}, {}) is None

    def test_granularity_difference_is_not_a_conflict(self):
        assert (
            qualifiers_conflict({"population": "adults"}, {"population": "adults over 65"})
            is None
        )

    def test_comparator_is_not_a_conflict_key(self):
        # "placebo" vs "control" is phrasing, not disagreement.
        assert qualifiers_conflict({"comparator": "placebo"}, {"comparator": "control"}) is None


class TestLanesRetainWhatMatters:
    """Each lane exists to guarantee a specific pair survives blocking."""

    def _generate(self, index, nodes, **overrides):
        settings = Phase2Settings(**overrides)
        gen = CandidateGenerator(index, settings, neighbors_of=_all_neighbors(nodes))
        gen.set_similarity(lambda a, b: 0.95)  # everything looks similar
        return gen.generate()

    def test_claim_and_its_negation_are_retained(self, world):
        _, index, nodes, ids = world
        pairs, _ = self._generate(index, nodes)
        keys = {p.key for p in pairs}
        affirm, negate = ids["rc_affirm"], ids["rc_negate"]
        assert CandidatePair.of(affirm, negate, "x").key in keys

    def test_polarity_lane_fires_even_below_similarity_floor(self, world):
        _, index, nodes, _ = world
        settings = Phase2Settings(knn_min_similarity=0.99)
        gen = CandidateGenerator(index, settings, neighbors_of=_all_neighbors(nodes))
        gen.set_similarity(lambda a, b: 0.10)  # kNN lane cannot fire at all
        _, report = gen.generate()
        assert report.per_lane["knn"] == 0
        assert report.per_lane["polarity"] > 0, "negations must not depend on similarity"

    def test_numeric_disagreement_pair_is_retained(self, world):
        _, index, nodes, ids = world
        pairs, _ = self._generate(index, nodes)
        keys = {p.key for p in pairs}
        assert CandidatePair.of(ids["rc_affirm"], ids["rc_big"], "x").key in keys

    def test_scope_mismatch_pair_is_retained(self, world):
        """adults vs children must reach the classifier so it can be DOWNGRADED.

        Scope mismatches are only reportable as non-contradictions if the pair
        is generated in the first place. Blocking them out would look like
        correct behaviour and would actually be information loss.
        """
        _, index, nodes, ids = world
        pairs, _ = self._generate(index, nodes)
        keys = {p.key for p in pairs}
        assert CandidatePair.of(ids["rc_child"], ids["rc_affirm"], "x").key in keys


class TestFragmentQuarantine:
    def test_fragments_excluded_by_default(self, world):
        _, index, nodes, _ = world
        gen = CandidateGenerator(index, Phase2Settings(), neighbors_of=_all_neighbors(nodes))
        gen.set_similarity(lambda a, b: 0.95)
        pairs, report = gen.generate()
        assert report.fragments_excluded == 1
        frag = next(f.node_id for f in index.facts.values() if f.is_fragment)
        assert all(frag not in p.key for p in pairs)

    def test_fragments_included_when_disabled(self, world):
        _, index, nodes, _ = world
        gen = CandidateGenerator(
            index, Phase2Settings(exclude_fragments=False), neighbors_of=_all_neighbors(nodes)
        )
        gen.set_similarity(lambda a, b: 0.95)
        _, report = gen.generate()
        assert report.fragments_excluded == 0


class TestTopicFilter:
    def test_hard_topic_filter_drops_cross_topic_pairs(self, world):
        _, index, nodes, _ = world
        gen = CandidateGenerator(
            index, Phase2Settings(hard_topic_filter=True), neighbors_of=_all_neighbors(nodes)
        )
        gen.set_similarity(lambda a, b: 0.95)
        pairs, report = gen.generate()
        assert report.dropped_by_topic_filter > 0
        for pair in pairs:
            assert index[pair.src].topic == index[pair.dst].topic

    def test_soft_by_default_keeps_cross_topic_pairs(self, world):
        _, index, nodes, _ = world
        gen = CandidateGenerator(index, Phase2Settings(), neighbors_of=_all_neighbors(nodes))
        gen.set_similarity(lambda a, b: 0.95)
        pairs, report = gen.generate()
        assert report.dropped_by_topic_filter == 0
        assert any(index[p.src].topic != index[p.dst].topic for p in pairs)


class TestDeterminismAndShape:
    def test_pairs_are_unordered_and_deduplicated(self):
        a = CandidatePair.of("n_b", "n_a", "knn", 0.9)
        b = CandidatePair.of("n_a", "n_b", "polarity", 0.7)
        assert a.key == b.key == ("n_a", "n_b")
        merged = a.merged_with(b)
        assert merged.lanes == {"knn", "polarity"}
        assert merged.similarity == 0.9

    def test_generation_is_deterministic(self, world):
        _, index, nodes, _ = world
        out = []
        for _ in range(3):
            gen = CandidateGenerator(index, Phase2Settings(), neighbors_of=_all_neighbors(nodes))
            gen.set_similarity(lambda a, b: 0.95)
            pairs, _ = gen.generate()
            out.append([p.key for p in pairs])
        assert out[0] == out[1] == out[2]

    def test_exhaustive_pairs_is_n_choose_2(self):
        ids = [f"n_{i}" for i in range(10)]
        assert len(exhaustive_pairs(ids)) == 45

    def test_no_self_pairs(self, world):
        _, index, nodes, _ = world
        gen = CandidateGenerator(index, Phase2Settings(), neighbors_of=_all_neighbors(nodes))
        gen.set_similarity(lambda a, b: 0.95)
        pairs, _ = gen.generate()
        assert all(p.src != p.dst for p in pairs)


class TestTextHelpers:
    def test_numbers_are_normalized(self):
        assert numbers_in("HR 0.50 and 0.5 and 10") == {"0.5", "10"}

    def test_salient_terms_drop_boilerplate(self):
        terms = salient_terms("This study found that patients had significant risk")
        assert "study" not in terms
        assert "patients" not in terms
