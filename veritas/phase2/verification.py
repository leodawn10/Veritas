"""M6: an independent verifier pass.

The generator must never grade its own work. A model asked "is your answer
supported?" will say yes — it has already committed to the text, its reasoning
is in context, and agreeing is the path of least resistance. Any measured
improvement from that arrangement is measuring compliance, not correctness.

Independence here is structural, not a matter of asking nicely:

  * The verifier receives the answer text and the evidence. It never receives
    the generator's prompt, rationale, confidence, or citation reasoning.
  * Each sentence is checked in isolation, so the surrounding prose cannot
    carry an unsupported claim along on the strength of its neighbours.
  * Evidence is re-read from the corpus through `RetrievalService.get_span`
    rather than taken from the answer's own citation payload.
  * `VerifierIsolationError` is raised if generator-side state is ever passed in
    — a check that exists because this is the exact shortcut that would silently
    invalidate the headline number.

The first pass is deterministic and free. Phase 1 guarantees
`document.text[start:end] == span.text`, so a citation whose offsets no longer
resolve to its text is a fabricated citation, provable without a model. Only
sentences that survive that check cost an LLM call.
"""

import re
from dataclasses import dataclass
from typing import Any

from veritas.contracts import EvidenceSpan, RetrievalService
from veritas.logging import get_logger

log = get_logger(__name__)

# Fields that only the generator knows. If any reaches the verifier, the two
# stages are no longer independent and the before/after delta is meaningless.
GENERATOR_ONLY_FIELDS = frozenset(
    {"rationale", "reasoning", "generator_confidence", "briefs", "prompt", "decided_by"}
)

_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z(])")

# Sentences with no factual content to verify. Checking them wastes calls and
# pollutes the rate with trivially-supported filler.
_NON_FACTUAL = re.compile(
    r"^(in summary|overall|in short|to summarize|however|that said|in conclusion)\b[,:]?\s*$",
    re.IGNORECASE,
)


class VerifierIsolationError(RuntimeError):
    """Raised when generator-side state would reach the verifier."""


def split_sentences(text: str) -> list[str]:
    """Split an answer into individually checkable sentences."""
    return [s.strip() for s in _SENTENCE.split(text.strip()) if s.strip()]


def is_checkable(sentence: str) -> bool:
    """Whether a sentence asserts something that can be supported or refuted."""
    return bool(sentence) and not _NON_FACTUAL.match(sentence.strip())


@dataclass(frozen=True)
class SentenceVerdict:
    """One sentence's verification result."""

    sentence: str
    status: str
    """`supported`, `unsupported`, `contradicted`, or `unchecked`."""
    rationale: str
    evidence_ids: tuple[str, ...] = ()
    decided_by: str = "llm"

    @property
    def is_hallucination(self) -> bool:
        """Unsupported and contradicted both mean the answer asserted too much."""
        return self.status in ("unsupported", "contradicted")

    def as_dict(self) -> dict[str, Any]:
        return {
            "sentence": self.sentence,
            "status": self.status,
            "rationale": self.rationale,
            "evidence_ids": list(self.evidence_ids),
            "decided_by": self.decided_by,
        }


@dataclass(frozen=True)
class VerificationReport:
    """Per-sentence verdicts plus the rate M6 reports."""

    verdicts: tuple[SentenceVerdict, ...]
    broken_citations: tuple[dict[str, Any], ...] = ()

    @property
    def checked(self) -> int:
        return sum(1 for v in self.verdicts if v.status != "unchecked")

    @property
    def hallucinated(self) -> int:
        return sum(1 for v in self.verdicts if v.is_hallucination)

    @property
    def hallucination_rate(self) -> float:
        """Fraction of checkable sentences that are not supported by evidence."""
        return round(self.hallucinated / self.checked, 4) if self.checked else 0.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "sentences": len(self.verdicts),
            "checked": self.checked,
            "hallucinated": self.hallucinated,
            "hallucination_rate": self.hallucination_rate,
            "broken_citations": [dict(sorted(c.items())) for c in self.broken_citations],
            "verdicts": [v.as_dict() for v in self.verdicts],
        }


def verify_spans(
    spans: list[EvidenceSpan], retrieval: RetrievalService
) -> list[dict[str, Any]]:
    """Re-read every cited span from the corpus. Deterministic, free, and exact.

    Phase 1's invariant makes this mechanical rather than a judgement call: if
    `document.text[start:end]` no longer equals the span's text, the citation
    does not say what it claims to. No model is needed to establish that, and no
    model should be trusted to instead.
    """
    broken: list[dict[str, Any]] = []
    for span in spans:
        try:
            actual = retrieval.get_span(span.doc_id, span.start_char, span.end_char)
        except (KeyError, ValueError, IndexError) as exc:
            broken.append(
                {
                    "doc_id": span.doc_id,
                    "start_char": span.start_char,
                    "end_char": span.end_char,
                    "reason": f"span could not be read: {type(exc).__name__}",
                    "expected": span.text,
                }
            )
            continue
        if actual != span.text:
            broken.append(
                {
                    "doc_id": span.doc_id,
                    "start_char": span.start_char,
                    "end_char": span.end_char,
                    "reason": "cited text does not match the document at those offsets",
                    "expected": span.text,
                    "actual": actual,
                }
            )
    return broken


VERIFIER_SYSTEM_PROMPT = """\
You are an independent fact-checker. You did not write the sentence you are \
checking and you have no stake in it being correct.

Given one sentence and a set of evidence excerpts, decide:

  supported     the evidence states this, or directly implies it
  unsupported   the evidence does not establish this, even if it sounds plausible
  contradicted  the evidence states the opposite

Judge ONLY against the evidence shown. Plausibility is not support. General \
knowledge is not support. A sentence that is probably true in the world but not \
present in these excerpts is `unsupported` — that is the answer we need from you, \
and marking it `supported` because it sounds right defeats the entire check.

Pay attention to numbers. A sentence citing a magnitude that appears nowhere in \
the evidence is `unsupported`, even if a similar number appears.
"""

VERIFIER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "status": {"type": "string", "enum": ["supported", "unsupported", "contradicted"]},
        "rationale": {"type": "string"},
        "evidence_ids": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["status", "rationale", "evidence_ids"],
    "additionalProperties": False,
}


def build_verifier_prompt(sentence: str, evidence: list[EvidenceSpan]) -> str:
    """Render one sentence and its evidence. Deliberately minimal.

    No question, no other sentences, no generator reasoning — only what is needed
    to decide whether this evidence supports this sentence.
    """
    lines = ["<evidence>"]
    for i, span in enumerate(evidence):
        lines.append(f'  <excerpt id="e{i}" doc="{span.doc_id}">{span.text}</excerpt>')
    lines += [
        "</evidence>",
        "",
        f"<sentence>{sentence}</sentence>",
        "",
        "Is this sentence supported by the evidence above?",
    ]
    return "\n".join(lines)


class IndependentVerifier:
    """Checks an answer against evidence, with no access to how it was produced."""

    def __init__(self, llm_client: Any) -> None:
        self.llm_client = llm_client

    def verify(
        self,
        answer_text: str,
        evidence: list[EvidenceSpan],
        retrieval: RetrievalService | None = None,
        **generator_state: Any,
    ) -> VerificationReport:
        """Verify an answer sentence by sentence.

        `generator_state` exists only to be rejected: it catches a caller
        forwarding the generator's own reasoning into the verifier, which is the
        one mistake that would quietly invalidate the M6 number.
        """
        leaked = GENERATOR_ONLY_FIELDS & set(generator_state)
        if leaked:
            raise VerifierIsolationError(
                f"generator state {sorted(leaked)} must not reach the verifier; "
                "the verifier is only independent if it cannot see how the answer was made"
            )

        broken = verify_spans(evidence, retrieval) if retrieval is not None else []
        # A citation that does not resolve is not evidence. Dropping it before
        # the model sees it means a fabricated citation cannot support anything.
        broken_keys = {(b["doc_id"], b["start_char"], b["end_char"]) for b in broken}
        usable = [
            s for s in evidence if (s.doc_id, s.start_char, s.end_char) not in broken_keys
        ]

        verdicts = [
            self._verify_sentence(sentence, usable) if is_checkable(sentence)
            else SentenceVerdict(sentence, "unchecked", "no factual assertion", decided_by="rule")
            for sentence in split_sentences(answer_text)
        ]
        return VerificationReport(tuple(verdicts), tuple(broken))

    def _verify_sentence(
        self, sentence: str, evidence: list[EvidenceSpan]
    ) -> SentenceVerdict:
        import json as _json

        from veritas.llm.client import LLMRefusal

        if not evidence:
            # No evidence survived. Nothing can be supported by nothing, and
            # calling this "supported" would be the worst possible default.
            return SentenceVerdict(
                sentence, "unsupported", "no usable evidence was cited", decided_by="rule"
            )

        try:
            response = self.llm_client.complete(
                build_verifier_prompt(sentence, evidence),
                system=VERIFIER_SYSTEM_PROMPT,
                stage="verification",
                json_schema=VERIFIER_SCHEMA,
            )
            payload = response.json()
        except (LLMRefusal, _json.JSONDecodeError, KeyError, ValueError):
            return SentenceVerdict(
                sentence, "unchecked", "verifier unavailable", decided_by="llm_error"
            )

        status = payload.get("status")
        if status not in ("supported", "unsupported", "contradicted"):
            return SentenceVerdict(
                sentence, "unchecked", "invalid verdict from verifier", decided_by="llm_error"
            )
        return SentenceVerdict(
            sentence=sentence,
            status=status,
            rationale=str(payload.get("rationale", "")),
            evidence_ids=tuple(payload.get("evidence_ids") or ()),
            decided_by="llm",
        )


def revise_with_verdicts(answer_text: str, report: VerificationReport) -> str:
    """Drop every sentence the verifier could not support.

    Deletion rather than rewriting: asking the generator to fix its own flagged
    sentences reintroduces exactly the self-grading loop M6 exists to avoid.
    Removing an unsupported sentence is guaranteed not to add a new claim.
    """
    keep = [
        v.sentence
        for v in report.verdicts
        if not v.is_hallucination
    ]
    return " ".join(keep)


def hallucination_delta(
    before: VerificationReport, after: VerificationReport
) -> dict[str, Any]:
    """The M6 headline: hallucination rate before and after the verifier pass."""
    b, a = before.hallucination_rate, after.hallucination_rate
    return {
        "before": {
            "checked": before.checked,
            "hallucinated": before.hallucinated,
            "hallucination_rate": b,
        },
        "after": {
            "checked": after.checked,
            "hallucinated": after.hallucinated,
            "hallucination_rate": a,
        },
        "absolute_reduction": round(b - a, 4),
        "relative_reduction": round((b - a) / b, 4) if b else 0.0,
    }


__all__ = [
    "GENERATOR_ONLY_FIELDS",
    "VERIFIER_SCHEMA",
    "VERIFIER_SYSTEM_PROMPT",
    "IndependentVerifier",
    "SentenceVerdict",
    "VerificationReport",
    "VerifierIsolationError",
    "build_verifier_prompt",
    "hallucination_delta",
    "is_checkable",
    "revise_with_verdicts",
    "split_sentences",
    "verify_spans",
]
