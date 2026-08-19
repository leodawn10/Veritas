"""Relation classification tests.

The LLM path is exercised against a fake SDK client, so these run offline and
free. What matters here is the wiring that decides what gets recorded as a
contradiction — and, just as importantly, what must never be silently recorded
as "no conflict".
"""

import json
from types import SimpleNamespace

import pytest

from veritas.contracts import ClaimNode, EvidenceSpan, node_id
from veritas.phase2.nli import NliPrediction
from veritas.phase2.relations import (
    RELATION_SCHEMA,
    LlmRelationClassifier,
    NliClassifier,
    RelationPrediction,
    build_edge,
    build_relation_prompt,
    tune_escalation_threshold,
)

pytestmark = pytest.mark.phase2


class FakeLLM:
    """Stands in for `AnthropicLLMClient`, recording what it was asked."""

    def __init__(self, payloads):
        self._payloads = list(payloads)
        self.calls: list[dict] = []

    def complete(self, prompt, *, system=None, stage="", json_schema=None, **kw):
        self.calls.append(
            {"prompt": prompt, "system": system, "stage": stage, "schema": json_schema}
        )
        payload = self._payloads.pop(0) if self._payloads else {}
        return SimpleNamespace(
            text=json.dumps(payload), json=lambda p=payload: p, cache_hit=False
        )


def _payload(relation, confidence=0.9, rationale="because", feature="opposite_direction"):
    return {
        "relation": relation,
        "confidence": confidence,
        "rationale": rationale,
        "deciding_feature": feature,
    }


def _nli(probs: dict[str, float]) -> NliPrediction:
    label = max(probs, key=lambda k: probs[k])
    mapping = {"entailment": "supports", "contradiction": "refutes", "neutral": "neutral"}
    return NliPrediction(
        relation=mapping[label],
        confidence=probs[label],
        probabilities=probs,
        forward=probs,
        backward=probs,
    )


class TestPrompt:
    def test_qualifiers_are_shown_explicitly(self):
        prompt = build_relation_prompt(
            "A reduces risk.",
            "A does not reduce risk.",
            {"population": "adults over 65", "effect_size": "10%"},
            {"population": "children"},
        )
        # Scope is what separates a contradiction from a mismatch, so it must be
        # in front of the model rather than left to be inferred from prose.
        assert "population=adults over 65" in prompt
        assert "population=children" in prompt
        assert "effect_size=10%" in prompt

    def test_absent_qualifiers_are_marked_not_omitted(self):
        prompt = build_relation_prompt("A.", "B.", {}, {})
        assert "(none stated)" in prompt

    def test_schema_is_closed_and_forces_a_rationale(self):
        assert RELATION_SCHEMA["additionalProperties"] is False
        assert "rationale" in RELATION_SCHEMA["required"]
        assert "deciding_feature" in RELATION_SCHEMA["required"]
        assert set(RELATION_SCHEMA["properties"]["relation"]["enum"]) == {
            "supports",
            "refutes",
            "neutral",
        }


class TestLlmClassifier:
    def test_parses_a_well_formed_response(self):
        client = FakeLLM([_payload("refutes", 0.88, "opposing verbs")])
        prediction = LlmRelationClassifier(client).classify([("A.", "B.")])[0]
        assert prediction.relation == "refutes"
        assert prediction.confidence == pytest.approx(0.88)
        assert prediction.rationale == "opposing verbs"
        assert prediction.decided_by == "llm"

    def test_calls_go_through_the_cached_client_with_the_schema(self):
        client = FakeLLM([_payload("neutral")])
        LlmRelationClassifier(client).classify([("A.", "B.")])
        call = client.calls[0]
        assert call["stage"] == "relation"
        assert call["schema"] is RELATION_SCHEMA
        assert "surfaces disagreement" in call["system"]

    def test_refusal_is_not_recorded_as_a_confident_neutral(self):
        """A refusal is an absent judgement, not evidence of no conflict."""
        from veritas.llm.client import LLMRefusal

        class Refusing:
            def complete(self, *a, **k):
                raise LLMRefusal("cyber", "declined")

        prediction = LlmRelationClassifier(Refusing()).classify([("A.", "B.")])[0]
        assert prediction.relation == "neutral"
        assert prediction.confidence == 0.0, "a refusal must carry zero confidence"
        assert prediction.decided_by == "llm_refused"

    def test_malformed_json_degrades_to_zero_confidence(self):
        class Broken:
            def complete(self, *a, **k):
                def _raise():
                    raise json.JSONDecodeError("bad", "", 0)

                return SimpleNamespace(text="{", json=_raise)

        prediction = LlmRelationClassifier(Broken()).classify([("A.", "B.")])[0]
        assert prediction.confidence == 0.0
        assert prediction.decided_by == "llm_error"

    def test_invalid_relation_label_is_rejected(self):
        client = FakeLLM([_payload("contradicts")])  # not in the enum
        prediction = LlmRelationClassifier(client).classify([("A.", "B.")])[0]
        assert prediction.relation == "neutral"
        assert prediction.confidence == 0.0


class TestNliAdapter:
    def test_margin_measures_uncertainty(self):
        confident = _nli({"contradiction": 0.9, "entailment": 0.05, "neutral": 0.05})
        unsure = _nli({"contradiction": 0.4, "entailment": 0.35, "neutral": 0.25})
        assert confident.margin > unsure.margin

    @pytest.mark.parametrize(
        "top,expected",
        [("contradiction", "refutes"), ("entailment", "supports"), ("neutral", "neutral")],
    )
    def test_prediction_maps_nli_labels_to_contract_relations(self, top, expected):
        probs = dict.fromkeys(("contradiction", "entailment", "neutral"), 0.05)
        probs[top] = 0.9
        assert _nli(probs).relation == expected

    def test_adapter_carries_probabilities_through(self):
        probs = {"contradiction": 0.7, "entailment": 0.2, "neutral": 0.1}
        prediction = NliClassifier._to_prediction(_nli(probs))
        assert prediction.decided_by == "nli"
        assert prediction.probabilities == probs


class TestEscalationTuning:
    def test_threshold_is_chosen_from_a_dev_split_not_hardcoded(self):
        # NLI is right when confident and wrong when unsure — the tuner should
        # find a threshold that escalates precisely the unsure band.
        predictions, gold = [], []
        for _ in range(8):
            predictions.append(_nli({"contradiction": 0.9, "entailment": 0.05, "neutral": 0.05}))
            gold.append("refutes")  # confident and correct
        for _ in range(2):
            predictions.append(_nli({"contradiction": 0.4, "entailment": 0.35, "neutral": 0.25}))
            gold.append("supports")  # unsure and wrong

        threshold, report = tune_escalation_threshold(predictions, gold, budget_fraction=0.30)
        assert threshold > 0.0
        assert report["chosen_threshold"] == threshold
        assert report["sweep"], "the sweep must be reported so the choice is auditable"

    def test_budget_is_respected(self):
        predictions = [
            _nli({"contradiction": 0.4, "entailment": 0.35, "neutral": 0.25}) for _ in range(10)
        ]
        gold = ["refutes"] * 10
        _, report = tune_escalation_threshold(predictions, gold, budget_fraction=0.10)
        chosen = report["chosen_threshold"]
        row = next(r for r in report["sweep"] if r["threshold"] == chosen)
        assert row["escalated_fraction"] <= 0.10

    def test_mismatched_lengths_raise(self):
        with pytest.raises(ValueError):
            tune_escalation_threshold([_nli({"neutral": 1.0})], ["neutral", "supports"])


class TestEdgeConstruction:
    def _node(self, member: str, text: str) -> ClaimNode:
        return ClaimNode(
            node_id=node_id([member]),
            canonical_text=text,
            member_raw_claim_ids=[member],
            source_ids=["src_a"],
            claim_type="causal",
            qualifiers={},
            cluster_confidence=0.9,
        )

    def test_refuting_edge_carries_a_contradiction_type(self):
        a, b = self._node("rc_a", "A reduces risk."), self._node("rc_b", "A does not reduce risk.")
        span = EvidenceSpan(doc_id="doc_1", start_char=0, end_char=5, text="hello")
        edge = build_edge(
            a,
            b,
            RelationPrediction("refutes", 0.9, "opposing verbs"),
            [span],
            contradiction_type="direct_negation",
        )
        assert edge.relation == "refutes"
        assert edge.contradiction_type == "direct_negation"
        assert edge.rationale == "opposing verbs"
        assert edge.evidence == [span]

    def test_contradiction_type_is_dropped_on_non_refuting_edges(self):
        """The contract forbids it; building it wrong must not raise later."""
        a, b = self._node("rc_a", "A reduces risk."), self._node("rc_b", "A lowers risk.")
        edge = build_edge(
            a,
            b,
            RelationPrediction("supports", 0.9, "same direction"),
            [],
            contradiction_type="direct_negation",
        )
        assert edge.contradiction_type is None

    def test_edge_ids_are_deterministic(self):
        a, b = self._node("rc_a", "A."), self._node("rc_b", "B.")
        prediction = RelationPrediction("neutral", 0.5, "")
        assert build_edge(a, b, prediction, []).edge_id == build_edge(a, b, prediction, []).edge_id

    def test_edge_validates_against_the_frozen_contract(self):
        a, b = self._node("rc_a", "A."), self._node("rc_b", "B.")
        edge = build_edge(a, b, RelationPrediction("refutes", 0.7, "r"), [])
        assert edge.model_dump()["relation"] == "refutes"
