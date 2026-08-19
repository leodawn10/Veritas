"""Answer synthesis tests.

The property under test is narrow and specific: an answer built from conflicting
evidence must carry both magnitudes, and must never contain a number that exists
in no source. `check_numeric_fidelity` is what makes that measurable, so most of
these tests are aimed at it rather than at the prose.
"""

import json
from types import SimpleNamespace

import pytest

from veritas.contracts import ClaimEdge, ClaimNode, edge_id
from veritas.phase2.synthesis import (
    SYNTHESIS_SCHEMA,
    ContradictionBrief,
    Position,
    Synthesizer,
    build_briefs,
    build_synthesis_prompt,
    check_numeric_fidelity,
    numbers_in_text,
)

pytestmark = pytest.mark.phase2


def position(node_id, text, *, belief=0.5, qualifiers=None, sources=("s1",)):
    return Position(
        node_id=node_id,
        text=text,
        source_ids=tuple(sources),
        belief=belief,
        qualifiers=qualifiers or {},
    )


LEFT = position("n1", "Vitamin D reduced fractures by 20%.", qualifiers={"effect_size": "20%"})
RIGHT = position("n2", "Vitamin D reduced fractures by 5%.", qualifiers={"effect_size": "5%"})
NUMERIC_BRIEF = ContradictionBrief(
    left=LEFT, right=RIGHT, contradiction_type="numeric_disagreement", rationale="magnitudes differ"
)


class TestNumberExtraction:
    @pytest.mark.parametrize(
        "text,expected",
        [
            ("reduced by 20%", [20.0]),
            ("an SMD of -0.26", [-0.26]),
            ("1,200 participants", [1200.0]),
            ("no numbers here", []),
            ("20% versus 5%", [20.0, 5.0]),
        ],
    )
    def test_magnitudes_are_parsed(self, text, expected):
        assert numbers_in_text(text) == expected

    def test_position_numbers_include_qualifiers(self):
        """Effect sizes often live in the qualifier, not the sentence."""
        p = position("n1", "Vitamin D reduced fractures.", qualifiers={"effect_size": "20%"})
        assert 20.0 in p.numbers


class TestNumericFidelity:
    def test_the_headline_failure_is_caught(self):
        """Splitting 20% and 5% into "roughly 12%" must be flagged."""
        report = check_numeric_fidelity(
            "Vitamin D reduces fractures by roughly 12%.", [LEFT, RIGHT], [NUMERIC_BRIEF]
        )
        assert report.is_faithful is False
        assert 12.0 in report.unsupported_numbers
        smoothed = report.smoothed_values
        assert len(smoothed) == 1
        assert smoothed[0]["value"] == 12.0
        assert smoothed[0]["between"] == [5.0, 20.0]

    def test_reporting_both_magnitudes_is_faithful(self):
        report = check_numeric_fidelity(
            "One trial found a 20% reduction; another found 5%.",
            [LEFT, RIGHT],
            [NUMERIC_BRIEF],
        )
        assert report.is_faithful is True
        assert report.unsupported_numbers == ()
        assert set(report.supported_numbers) == {5.0, 20.0}

    def test_a_range_spanning_both_endpoints_is_allowed(self):
        """"between 5% and 20%" states both real values and invents nothing."""
        report = check_numeric_fidelity(
            "Estimates range between 5% and 20%.", [LEFT, RIGHT], [NUMERIC_BRIEF]
        )
        assert report.is_faithful is True

    def test_a_number_outside_the_range_is_unsupported_but_not_smoothing(self):
        """Fabrication and averaging are different errors and reported separately."""
        report = check_numeric_fidelity(
            "Vitamin D reduces fractures by 45%.", [LEFT, RIGHT], [NUMERIC_BRIEF]
        )
        assert 45.0 in report.unsupported_numbers
        assert report.smoothed_values == ()

    def test_endpoints_are_not_treated_as_smoothing(self):
        report = check_numeric_fidelity("A 20% reduction.", [LEFT, RIGHT], [NUMERIC_BRIEF])
        assert report.smoothed_values == ()
        assert report.is_faithful is True

    def test_scope_mismatches_do_not_trigger_the_smoothing_rule(self):
        """Different populations are not disputed magnitudes.

        Two findings about different groups are both correct, so a value between
        them is not a blend of a conflict — there is no conflict to blend.
        """
        brief = ContradictionBrief(
            left=LEFT, right=RIGHT, contradiction_type="scope_mismatch",
            rationale="different populations", downgraded=True,
        )
        report = check_numeric_fidelity("Around 12%.", [LEFT, RIGHT], [brief])
        assert report.smoothed_values == ()

    def test_hedges_are_surfaced_even_when_numbers_check_out(self):
        report = check_numeric_fidelity(
            "Sources broadly consistent: 20% and 5%.", [LEFT, RIGHT], [NUMERIC_BRIEF]
        )
        assert "broadly consistent" in report.hedge_phrases
        assert report.is_faithful is True, "a hedge is a warning, not a fidelity failure"

    def test_answer_with_no_numbers_is_trivially_faithful(self):
        report = check_numeric_fidelity("The evidence is mixed.", [LEFT, RIGHT], [NUMERIC_BRIEF])
        assert report.is_faithful is True

    def test_identical_magnitudes_are_not_a_dispute(self):
        same = ContradictionBrief(
            left=position("n1", "Reduced by 20%.", qualifiers={"effect_size": "20%"}),
            right=position("n2", "Did not reduce.", qualifiers={"effect_size": "20%"}),
            contradiction_type="direct_negation", rationale="polarity",
        )
        report = check_numeric_fidelity("A 20% reduction.", [LEFT, RIGHT], [same])
        assert report.smoothed_values == ()


class TestPromptConstruction:
    def test_disputed_magnitudes_are_stated_with_an_explicit_instruction(self):
        prompt = build_synthesis_prompt("Does D help?", [LEFT, RIGHT], [NUMERIC_BRIEF])
        assert "Do not average" in prompt
        assert "20.0" in prompt and "5.0" in prompt

    def test_scope_mismatch_is_framed_as_not_a_conflict(self):
        brief = ContradictionBrief(
            left=LEFT, right=RIGHT, contradiction_type="scope_mismatch",
            rationale="different populations", downgraded=True,
        )
        prompt = build_synthesis_prompt("Does D help?", [LEFT, RIGHT], [brief])
        assert "different_scope" in prompt
        assert "NOT a conflict" in prompt
        assert "<conflict" not in prompt

    def test_claims_carry_their_qualifiers_and_sources(self):
        prompt = build_synthesis_prompt("Does D help?", [LEFT], [])
        assert "effect_size=20%" in prompt
        assert "s1" in prompt

    def test_no_disagreements_means_no_disagreement_block(self):
        assert "<disagreements>" not in build_synthesis_prompt("Q?", [LEFT], [])

    def test_system_prompt_forbids_averaging_first(self):
        from veritas.phase2.synthesis import SYNTHESIS_SYSTEM_PROMPT

        assert "NEVER average" in SYNTHESIS_SYSTEM_PROMPT
        # It must be rule 1 — ordering communicates priority to the model.
        assert SYNTHESIS_SYSTEM_PROMPT.index("NEVER average") < SYNTHESIS_SYSTEM_PROMPT.index("2.")


class TestBriefConstruction:
    def _node(self, node_id, text, qualifiers=None):
        return ClaimNode(
            node_id=node_id,
            canonical_text=text,
            member_raw_claim_ids=[f"rc_{node_id}"],
            source_ids=["s1"],
            claim_type="causal",
            qualifiers=qualifiers or {},
            cluster_confidence=0.9,
        )

    def _edge(self, src, dst, relation, contradiction_type=None):
        return ClaimEdge(
            edge_id=edge_id(src, dst, relation),
            src_node_id=src,
            dst_node_id=dst,
            relation=relation,
            confidence=0.9,
            rationale="because",
            evidence=[],
            contradiction_type=contradiction_type if relation == "refutes" else None,
        )

    def _nodes(self):
        return {
            "n1": self._node("n1", "Reduced by 20%.", {"effect_size": "20%"}),
            "n2": self._node("n2", "Reduced by 5%.", {"effect_size": "5%"}),
        }

    def test_only_refuting_edges_become_briefs(self):
        edges = [self._edge("n1", "n2", "supports"), self._edge("n1", "n2", "refutes")]
        briefs = build_briefs(self._nodes(), edges, {})
        assert len(briefs) == 1

    def test_briefs_are_deterministic_in_order(self):
        nodes = self._nodes()
        edges = [self._edge("n1", "n2", "refutes")]
        first = build_briefs(nodes, edges, {})
        second = build_briefs(nodes, list(reversed(edges)), {})
        assert [b.left.node_id for b in first] == [b.left.node_id for b in second]

    def test_missing_node_is_skipped_not_fabricated(self):
        edges = [self._edge("n1", "n_missing", "refutes")]
        assert build_briefs(self._nodes(), edges, {}) == []

    def test_typology_overrides_carry_the_downgrade(self):
        edges = [self._edge("n1", "n2", "refutes", "direct_negation")]
        briefs = build_briefs(
            self._nodes(), edges, {}, {edges[0].edge_id: ("scope_mismatch", True)}
        )
        assert briefs[0].contradiction_type == "scope_mismatch"
        assert briefs[0].downgraded is True

    def test_beliefs_are_attached_to_positions(self):
        briefs = build_briefs(self._nodes(), [self._edge("n1", "n2", "refutes")], {"n1": 0.8})
        assert briefs[0].left.belief == pytest.approx(0.8)
        assert briefs[0].right.belief == pytest.approx(0.5), "unknown belief is uninformed"


class TestSynthesizer:
    class FakeLLM:
        def __init__(self, payload):
            self.payload = payload
            self.calls = []

        def complete(self, prompt, *, system=None, stage="", json_schema=None, **kw):
            self.calls.append({"prompt": prompt, "stage": stage, "schema": json_schema})
            return SimpleNamespace(json=lambda: self.payload)

    def test_answer_is_parsed_and_routed_through_the_cached_client(self):
        client = self.FakeLLM(
            {"answer": "One trial found 20%, another 5%.",
             "reports_disagreement": True, "cited_node_ids": ["n1", "n2"]}
        )
        answer = Synthesizer(client).synthesize("Does D help?", [LEFT, RIGHT], [NUMERIC_BRIEF])
        assert answer.reports_disagreement is True
        assert answer.cited_node_ids == ("n1", "n2")
        assert client.calls[0]["stage"] == "synthesis"
        assert client.calls[0]["schema"] is SYNTHESIS_SCHEMA

    def test_citations_to_unknown_nodes_are_dropped(self):
        """A node id the model invented is not a citation."""
        client = self.FakeLLM(
            {"answer": "x", "reports_disagreement": False, "cited_node_ids": ["n1", "n_ghost"]}
        )
        answer = Synthesizer(client).synthesize("Q?", [LEFT, RIGHT], [])
        assert answer.cited_node_ids == ("n1",)

    def test_refusal_yields_an_absent_answer_not_an_empty_one(self):
        from veritas.llm.client import LLMRefusal

        class Refusing:
            def complete(self, *a, **k):
                raise LLMRefusal("policy", "declined")

        answer = Synthesizer(Refusing()).synthesize("Q?", [LEFT], [])
        assert answer.decided_by == "llm_error"
        assert answer.reports_disagreement is False

    def test_malformed_json_is_survivable(self):
        class Broken:
            def complete(self, *a, **k):
                def _raise():
                    raise json.JSONDecodeError("bad", "", 0)

                return SimpleNamespace(json=_raise)

        assert Synthesizer(Broken()).synthesize("Q?", [LEFT], []).decided_by == "llm_error"

    def test_briefs_are_retained_on_the_answer_for_auditing(self):
        client = self.FakeLLM({"answer": "x", "reports_disagreement": True, "cited_node_ids": []})
        answer = Synthesizer(client).synthesize("Q?", [LEFT, RIGHT], [NUMERIC_BRIEF])
        assert len(answer.briefs) == 1
        assert answer.as_dict()["contradictions"][0]["contradiction_type"] == "numeric_disagreement"


def test_end_to_end_a_smoothed_answer_fails_its_own_check():
    """The generator can still smooth; the point is that it is caught, not trusted."""
    client = TestSynthesizer.FakeLLM(
        {"answer": "Vitamin D reduces fractures by about 12%.",
         "reports_disagreement": False, "cited_node_ids": ["n1", "n2"]}
    )
    answer = Synthesizer(client).synthesize("Does D help?", [LEFT, RIGHT], [NUMERIC_BRIEF])
    report = check_numeric_fidelity(answer.text, [LEFT, RIGHT], list(answer.briefs))
    assert report.is_faithful is False
    assert report.smoothed_values[0]["value"] == 12.0
