"""Contradiction typology tests.

The rule that earns its keep here is `scope_mismatch`. Everything else classifies
a conflict; that one decides a pair is *not* a conflict at all, so it is the only
rule that can suppress a finding. Most of these tests exist to pin down when it
fires and — just as importantly — when it must not.
"""

import json
from datetime import date
from types import SimpleNamespace

import pytest

from veritas.contracts import Source
from veritas.phase2.nodeindex import NodeFacts, numbers_in, salient_terms
from veritas.phase2.typology import (
    SCOPE_KEYS,
    TEMPORAL_DRIFT_YEARS,
    TYPOLOGY_SCHEMA,
    ContradictionTyper,
    TypologyResult,
    classify_contradiction,
    downgrade_summary,
)

pytestmark = pytest.mark.phase2


def facts(
    node_id: str,
    text: str,
    *,
    polarity: str = "affirms",
    qualifiers: dict | None = None,
    source_ids: tuple[str, ...] = ("src_a",),
    topic: str = "vitamin_d",
) -> NodeFacts:
    return NodeFacts(
        node_id=node_id,
        text=text,
        claim_type="causal",
        polarity=polarity,
        topic=topic,
        source_ids=source_ids,
        qualifiers=qualifiers or {},
        numbers=numbers_in(text),
        terms=salient_terms(text),
        is_fragment=False,
    )


def source(
    source_id: str,
    *,
    source_type: str = "peer_reviewed",
    published_at: date | None = None,
    publisher: str = "Test Journal",
) -> Source:
    return Source(
        source_id=source_id,
        uri=f"https://example.org/{source_id}",
        title=f"Study {source_id}",
        source_type=source_type,
        publisher=publisher,
        published_at=published_at,
        metadata={},
    )


SOURCES = {"src_a": source("src_a"), "src_b": source("src_b")}


class TestScopeMismatch:
    """The downgrade rule — the one that suppresses findings."""

    @pytest.mark.parametrize("key", SCOPE_KEYS)
    def test_each_scope_key_downgrades(self, key):
        a = facts("n1", "Vitamin D reduces fractures.", qualifiers={key: "adults over 65"})
        b = facts("n2", "Vitamin D does not reduce fractures.", qualifiers={key: "children"})
        result = classify_contradiction(a, b, SOURCES)
        assert result.contradiction_type == "scope_mismatch"
        assert result.downgraded is True, f"{key} disagreement must not read as a conflict"

    def test_rationale_names_the_conflicting_values(self):
        a = facts("n1", "Reduces risk.", qualifiers={"population": "adults over 65"})
        b = facts("n2", "Does not reduce risk.", qualifiers={"population": "children"})
        rationale = classify_contradiction(a, b, SOURCES).rationale
        assert "population" in rationale
        assert "adults over 65" in rationale and "children" in rationale

    def test_scope_beats_polarity(self):
        """A polarity flip across different populations is still a scope mismatch.

        This ordering is the whole point: checked after `direct_negation`, every
        scope mismatch with opposing polarity would be reported as a real
        contradiction, which is the exact error the typology exists to prevent.
        """
        a = facts(
            "n1", "D reduces fractures.", polarity="affirms",
            qualifiers={"population": "elderly"},
        )
        b = facts(
            "n2", "D does not reduce fractures.", polarity="denies",
            qualifiers={"population": "infants"},
        )
        result = classify_contradiction(a, b, SOURCES)
        assert result.contradiction_type == "scope_mismatch"
        assert result.downgraded is True

    def test_scope_beats_numeric(self):
        """Different magnitudes in different populations are not a numeric conflict."""
        a = facts("n1", "Reduces risk.", qualifiers={"population": "elderly", "effect_size": "20%"})
        b = facts("n2", "Reduces risk.", qualifiers={"population": "children", "effect_size": "5%"})
        assert classify_contradiction(a, b, SOURCES).contradiction_type == "scope_mismatch"

    def test_matching_scope_does_not_downgrade(self):
        """Same population must fall through — otherwise nothing is ever a conflict."""
        a = facts(
            "n1", "D reduces fractures.", polarity="affirms",
            qualifiers={"population": "elderly"},
        )
        b = facts(
            "n2", "D does not reduce fractures.", polarity="denies",
            qualifiers={"population": "elderly"},
        )
        result = classify_contradiction(a, b, SOURCES)
        assert result.contradiction_type == "direct_negation"
        assert result.downgraded is False

    def test_missing_qualifier_does_not_downgrade(self):
        """An absent population is not a different population.

        Phase 1 leaves qualifiers empty when it cannot extract them. Treating
        absence as disagreement would downgrade most real conflicts in the graph,
        since qualifier coverage is far from complete.
        """
        a = facts(
            "n1", "D reduces fractures.", polarity="affirms",
            qualifiers={"population": "elderly"},
        )
        b = facts(
            "n2", "D does not reduce fractures.", polarity="denies", qualifiers={},
        )
        assert classify_contradiction(a, b, SOURCES).contradiction_type == "direct_negation"


class TestNumericDisagreement:
    def test_different_magnitudes_same_scope(self):
        a = facts("n1", "Reduces risk.", qualifiers={"effect_size": "20%"})
        b = facts("n2", "Reduces risk.", qualifiers={"effect_size": "5%"})
        result = classify_contradiction(a, b, SOURCES)
        assert result.contradiction_type == "numeric_disagreement"
        assert result.downgraded is False, "a real magnitude conflict must not be softened"

    def test_identical_magnitudes_are_not_a_disagreement(self):
        a = facts("n1", "Reduces risk.", polarity="affirms", qualifiers={"effect_size": "20%"})
        b = facts(
            "n2", "Does not reduce risk.", polarity="denies",
            qualifiers={"effect_size": "20%"},
        )
        assert classify_contradiction(a, b, SOURCES).contradiction_type == "direct_negation"

    def test_undetermined_direction_is_disclosed_not_hidden(self):
        a = facts("n1", "Vitamin D and bones.", qualifiers={"effect_size": "20%"})
        b = facts("n2", "Vitamin D and bones.", qualifiers={"effect_size": "5%"})
        assert "direction not established" in classify_contradiction(a, b, SOURCES).rationale


class TestDirectNegation:
    def test_opposing_polarity(self):
        a = facts("n1", "D reduces fractures.", polarity="affirms")
        b = facts("n2", "D does not reduce fractures.", polarity="denies")
        assert classify_contradiction(a, b, SOURCES).contradiction_type == "direct_negation"

    def test_mixed_polarity_is_not_a_negation(self):
        """`mixed` means the extractor was unsure, not that the claim denies."""
        a = facts("n1", "D reduces fractures.", polarity="affirms")
        b = facts("n2", "Evidence on D is unclear.", polarity="mixed")
        assert classify_contradiction(a, b, SOURCES).contradiction_type != "direct_negation"


class TestTemporalDrift:
    def test_large_gap_reads_as_supersession(self):
        sources = {
            "src_old": source("src_old", published_at=date(2005, 1, 1)),
            "src_new": source("src_new", published_at=date(2020, 1, 1)),
        }
        a = facts("n1", "D reduces fractures.", source_ids=("src_old",))
        b = facts("n2", "D reduces fractures.", source_ids=("src_new",))
        result = classify_contradiction(a, b, sources)
        assert result.contradiction_type == "temporal_drift"
        assert "2005" in result.rationale and "2020" in result.rationale

    def test_small_gap_is_not_drift(self):
        sources = {
            "src_a": source("src_a", published_at=date(2019, 1, 1)),
            "src_b": source("src_b", published_at=date(2020, 1, 1)),
        }
        a = facts("n1", "D reduces fractures.", source_ids=("src_a",))
        b = facts("n2", "D reduces fractures.", source_ids=("src_b",))
        assert classify_contradiction(a, b, sources).contradiction_type != "temporal_drift"

    def test_threshold_is_generous_by_design(self):
        assert TEMPORAL_DRIFT_YEARS >= 5, (
            "a short window would label contemporaneous studies as supersession"
        )


class TestMethodological:
    def test_rigor_gap_explains_the_disagreement(self):
        sources = {
            "src_j": source("src_j", source_type="peer_reviewed"),
            "src_n": source("src_n", source_type="news"),
        }
        a = facts("n1", "D reduces fractures.", source_ids=("src_j",))
        b = facts("n2", "D reduces fractures.", source_ids=("src_n",))
        assert classify_contradiction(a, b, sources).contradiction_type == "methodological"

    def test_equal_rigor_falls_through_to_undetermined(self):
        a = facts("n1", "D reduces fractures.")
        b = facts("n2", "D reduces fractures.", source_ids=("src_b",))
        result = classify_contradiction(a, b, SOURCES)
        assert result.contradiction_type is None
        assert result.decided_by == "undetermined"


class TestLlmFallback:
    class FakeLLM:
        def __init__(self, payload):
            self.payload = payload
            self.calls = []

        def complete(self, prompt, *, system=None, stage="", json_schema=None, **kw):
            self.calls.append({"prompt": prompt, "stage": stage, "schema": json_schema})
            return SimpleNamespace(json=lambda: self.payload)

    def _undetermined_pair(self):
        return facts("n1", "D and bones."), facts("n2", "D and bones.", source_ids=("src_b",))

    def test_llm_is_not_called_when_rules_decide(self):
        client = self.FakeLLM(
            {"contradiction_type": "methodological", "rationale": "",
             "is_real_conflict": True}
        )
        a = facts("n1", "D reduces fractures.", polarity="affirms")
        b = facts("n2", "D does not reduce fractures.", polarity="denies")
        result = ContradictionTyper(SOURCES, client).classify(a, b)
        assert result.decided_by == "rule:polarity"
        assert client.calls == [], "rules must short-circuit the paid call"

    def test_llm_fills_in_when_rules_are_silent(self):
        client = self.FakeLLM(
            {"contradiction_type": "scope_mismatch",
             "rationale": "different cohorts", "is_real_conflict": False}
        )
        result = ContradictionTyper(SOURCES, client).classify(*self._undetermined_pair())
        assert result.contradiction_type == "scope_mismatch"
        assert result.decided_by == "llm"
        assert result.downgraded is True
        assert client.calls[0]["stage"] == "typology"

    def test_llm_claiming_a_real_conflict_is_not_downgraded(self):
        client = self.FakeLLM(
            {"contradiction_type": "direct_negation", "rationale": "r", "is_real_conflict": True}
        )
        result = ContradictionTyper(SOURCES, client).classify(*self._undetermined_pair())
        assert result.downgraded is False

    def test_invalid_type_from_model_is_rejected(self):
        client = self.FakeLLM(
            {"contradiction_type": "vibes", "rationale": "", "is_real_conflict": True}
        )
        result = ContradictionTyper(SOURCES, client).classify(*self._undetermined_pair())
        assert result.contradiction_type is None
        assert result.decided_by == "llm_error"

    def test_refusal_does_not_invent_a_type(self):
        from veritas.llm.client import LLMRefusal

        class Refusing:
            def complete(self, *a, **k):
                raise LLMRefusal("policy", "declined")

        result = ContradictionTyper(SOURCES, Refusing()).classify(*self._undetermined_pair())
        assert result.contradiction_type is None
        assert result.decided_by == "llm_error"

    def test_malformed_json_is_survivable(self):
        class Broken:
            def complete(self, *a, **k):
                def _raise():
                    raise json.JSONDecodeError("bad", "", 0)

                return SimpleNamespace(json=_raise)

        result = ContradictionTyper(SOURCES, Broken()).classify(*self._undetermined_pair())
        assert result.decided_by == "llm_error"

    def test_no_client_leaves_the_pair_undetermined(self):
        result = ContradictionTyper(SOURCES, None).classify(*self._undetermined_pair())
        assert result.decided_by == "undetermined"


class TestSchemaAndSummary:
    def test_schema_is_closed_and_carries_the_downgrade_flag(self):
        assert TYPOLOGY_SCHEMA["additionalProperties"] is False
        assert "is_real_conflict" in TYPOLOGY_SCHEMA["required"]
        assert "rationale" in TYPOLOGY_SCHEMA["required"]

    def test_downgrade_summary_reports_the_m3_metric(self):
        results = [
            TypologyResult("scope_mismatch", "", "rule:scope", downgraded=True),
            TypologyResult("scope_mismatch", "", "rule:scope", downgraded=True),
            TypologyResult("direct_negation", "", "rule:polarity"),
            TypologyResult(None, "", "undetermined"),
        ]
        summary = downgrade_summary(results)
        assert summary["typed"] == 4
        assert summary["downgraded"] == 2
        assert summary["downgrade_rate"] == pytest.approx(0.5)
        assert summary["undetermined"] == 1
        assert summary["by_type"]["scope_mismatch"] == 2
        assert summary["decided_by"]["rule:scope"] == 2

    def test_empty_summary_does_not_divide_by_zero(self):
        assert downgrade_summary([])["downgrade_rate"] == 0.0
