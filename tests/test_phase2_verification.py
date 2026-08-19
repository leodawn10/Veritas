"""Independent verifier tests.

The M6 number is only meaningful if the verifier genuinely cannot see how the
answer was produced. Most of these tests defend that boundary; the rest cover the
deterministic span check, which catches fabricated citations without a model.
"""

import json
from types import SimpleNamespace

import pytest

from veritas.contracts import EvidenceSpan
from veritas.phase2.verification import (
    GENERATOR_ONLY_FIELDS,
    IndependentVerifier,
    SentenceVerdict,
    VerificationReport,
    VerifierIsolationError,
    build_verifier_prompt,
    hallucination_delta,
    is_checkable,
    revise_with_verdicts,
    split_sentences,
    verify_spans,
)

pytestmark = pytest.mark.phase2

DOC = "Vitamin D reduced fractures by 20% in adults over 65. Coffee had no effect."
SPAN = EvidenceSpan(doc_id="doc_1", start_char=0, end_char=51, text=DOC[0:51])


class FakeRetrieval:
    """Serves spans from an in-memory document, honouring Phase 1's invariant."""

    def __init__(self, docs=None):
        self.docs = docs or {"doc_1": DOC}

    def get_span(self, doc_id, start, end):
        return self.docs[doc_id][start:end]


class FakeVerifier:
    def __init__(self, payloads):
        self._payloads = list(payloads)
        self.calls = []

    def complete(self, prompt, *, system=None, stage="", json_schema=None, **kw):
        self.calls.append({"prompt": prompt, "system": system, "stage": stage})
        payload = self._payloads.pop(0) if self._payloads else {}
        return SimpleNamespace(json=lambda p=payload: p)


def verdict(status, rationale="r", evidence_ids=("e0",)):
    return {"status": status, "rationale": rationale, "evidence_ids": list(evidence_ids)}


class TestIndependence:
    """The structural guarantee the headline number depends on."""

    @pytest.mark.parametrize("field", sorted(GENERATOR_ONLY_FIELDS))
    def test_generator_state_is_rejected(self, field):
        verifier = IndependentVerifier(FakeVerifier([verdict("supported")]))
        with pytest.raises(VerifierIsolationError, match=field):
            verifier.verify("A claim.", [SPAN], **{field: "anything"})

    def test_prompt_contains_only_the_sentence_and_evidence(self):
        """No question, no sibling sentences, no generator reasoning."""
        prompt = build_verifier_prompt("Vitamin D reduced fractures by 20%.", [SPAN])
        assert "Vitamin D reduced fractures by 20%." in prompt
        assert SPAN.text in prompt
        for leaked in ("rationale", "belief", "reports_disagreement", "confidence"):
            assert leaked not in prompt

    def test_sentences_are_checked_one_at_a_time(self):
        """A supported neighbour must not carry an unsupported sentence along."""
        client = FakeVerifier([verdict("supported"), verdict("unsupported")])
        report = IndependentVerifier(client).verify(
            "Vitamin D reduced fractures by 20%. Coffee cures cancer.", [SPAN]
        )
        assert len(client.calls) == 2
        assert [v.status for v in report.verdicts] == ["supported", "unsupported"]
        # Each call must carry exactly one sentence.
        assert "Coffee cures cancer." not in client.calls[0]["prompt"]

    def test_system_prompt_forbids_crediting_plausibility(self):
        from veritas.phase2.verification import VERIFIER_SYSTEM_PROMPT

        assert "Plausibility is not support" in VERIFIER_SYSTEM_PROMPT
        assert "independent fact-checker" in VERIFIER_SYSTEM_PROMPT


class TestSpanVerification:
    """Deterministic, free, and not a judgement call."""

    def test_a_matching_span_is_clean(self):
        assert verify_spans([SPAN], FakeRetrieval()) == []

    def test_a_fabricated_citation_is_caught_without_a_model(self):
        fake = EvidenceSpan(doc_id="doc_1", start_char=0, end_char=20, text="Vitamin D cures all!")
        broken = verify_spans([fake], FakeRetrieval())
        assert len(broken) == 1
        assert "does not match" in broken[0]["reason"]
        assert broken[0]["actual"] == DOC[0:20]

    def test_an_unreadable_span_is_reported_not_raised(self):
        missing = EvidenceSpan(doc_id="doc_missing", start_char=0, end_char=5, text="hello")
        broken = verify_spans([missing], FakeRetrieval())
        assert len(broken) == 1
        assert "could not be read" in broken[0]["reason"]

    def test_broken_citations_cannot_support_a_sentence(self):
        """A citation that does not resolve is dropped before the model sees it."""
        fake = EvidenceSpan(doc_id="doc_1", start_char=0, end_char=20, text="Vitamin D cures all!")
        client = FakeVerifier([verdict("supported")])
        report = IndependentVerifier(client).verify("Vitamin D cures all.", [fake], FakeRetrieval())
        assert len(report.broken_citations) == 1
        assert report.verdicts[0].status == "unsupported"
        assert report.verdicts[0].decided_by == "rule"
        assert client.calls == [], "no evidence survived, so there was nothing to ask about"


class TestSentenceHandling:
    @pytest.mark.parametrize(
        "text,count",
        [
            ("One sentence.", 1),
            ("First. Second.", 2),
            ("A 20% drop. Then more.", 2),
            ("", 0),
        ],
    )
    def test_splitting(self, text, count):
        assert len(split_sentences(text)) == count

    @pytest.mark.parametrize("filler", ["In summary,", "Overall", "However,"])
    def test_non_factual_sentences_are_not_checkable(self, filler):
        assert is_checkable(filler) is False

    def test_factual_sentences_are_checkable(self):
        assert is_checkable("Vitamin D reduced fractures by 20%.") is True

    def test_unchecked_sentences_do_not_dilute_the_rate(self):
        client = FakeVerifier([verdict("unsupported")])
        report = IndependentVerifier(client).verify("In summary, Coffee cures cancer.", [SPAN])
        # One checkable sentence, one hallucination -> 1.0, not 0.5.
        assert report.checked == 1
        assert report.hallucination_rate == 1.0


class TestVerdictsAndRates:
    def _report(self, statuses):
        return VerificationReport(
            tuple(SentenceVerdict(f"s{i}", s, "r") for i, s in enumerate(statuses))
        )

    def test_both_failure_modes_count_as_hallucination(self):
        assert self._report(["unsupported"]).hallucinated == 1
        assert self._report(["contradicted"]).hallucinated == 1
        assert self._report(["supported"]).hallucinated == 0

    def test_rate_is_over_checkable_sentences(self):
        report = self._report(["supported", "unsupported", "unchecked"])
        assert report.checked == 2
        assert report.hallucination_rate == 0.5

    def test_empty_report_does_not_divide_by_zero(self):
        assert self._report([]).hallucination_rate == 0.0

    def test_revision_removes_only_unsupported_sentences(self):
        report = VerificationReport(
            (
                SentenceVerdict("Vitamin D reduced fractures by 20%.", "supported", "r"),
                SentenceVerdict("Coffee cures cancer.", "unsupported", "r"),
            )
        )
        revised = revise_with_verdicts("ignored", report)
        assert revised == "Vitamin D reduced fractures by 20%."
        assert "Coffee" not in revised

    def test_revision_never_adds_new_text(self):
        """Deleting is safe; rewriting would reintroduce self-grading."""
        report = VerificationReport(
            (SentenceVerdict("A supported claim.", "supported", "r"),
             SentenceVerdict("A bad claim.", "unsupported", "r"))
        )
        revised = revise_with_verdicts("A supported claim. A bad claim.", report)
        assert set(split_sentences(revised)) <= {"A supported claim.", "A bad claim."}

    def test_delta_is_the_headline_number(self):
        before = self._report(["supported", "unsupported", "unsupported", "unsupported"])
        after = self._report(["supported", "unchecked", "unchecked", "unchecked"])
        delta = hallucination_delta(before, after)
        assert delta["before"]["hallucination_rate"] == 0.75
        assert delta["after"]["hallucination_rate"] == 0.0
        assert delta["absolute_reduction"] == 0.75
        assert delta["relative_reduction"] == 1.0

    def test_delta_handles_a_clean_baseline(self):
        clean = self._report(["supported"])
        assert hallucination_delta(clean, clean)["relative_reduction"] == 0.0


class TestVerifierFailureModes:
    def test_refusal_is_unchecked_not_supported(self):
        """A missing verdict must never be recorded as a pass."""
        from veritas.llm.client import LLMRefusal

        class Refusing:
            def complete(self, *a, **k):
                raise LLMRefusal("policy", "declined")

        report = IndependentVerifier(Refusing()).verify("A claim.", [SPAN])
        assert report.verdicts[0].status == "unchecked"
        assert report.verdicts[0].decided_by == "llm_error"
        assert report.hallucinated == 0
        assert report.checked == 0

    def test_malformed_json_is_unchecked(self):
        class Broken:
            def complete(self, *a, **k):
                def _raise():
                    raise json.JSONDecodeError("bad", "", 0)

                return SimpleNamespace(json=_raise)

        report = IndependentVerifier(Broken()).verify("A claim.", [SPAN])
        assert report.verdicts[0].status == "unchecked"

    def test_invalid_status_is_rejected(self):
        client = FakeVerifier([verdict("probably fine")])
        report = IndependentVerifier(client).verify("A claim.", [SPAN])
        assert report.verdicts[0].status == "unchecked"

    def test_no_evidence_at_all_is_unsupported(self):
        client = FakeVerifier([verdict("supported")])
        report = IndependentVerifier(client).verify("A claim.", [])
        assert report.verdicts[0].status == "unsupported"
        assert client.calls == []

    def test_calls_are_routed_to_the_verification_stage(self):
        client = FakeVerifier([verdict("supported")])
        IndependentVerifier(client).verify("A claim.", [SPAN])
        assert client.calls[0]["stage"] == "verification"
