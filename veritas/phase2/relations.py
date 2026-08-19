"""M2: relation classification — three classifiers, one interface.

  (a) `NliRelationClassifier`   local cross-encoder; cheap, fast, no API key
  (b) `LlmRelationClassifier`   structured output + forced rationale
  (c) `HybridRelationClassifier` NLI everywhere, LLM on the uncertain band

The hybrid exists because of arithmetic, not fashion. Classifying the 14,093
blocked candidate pairs with an LLM costs roughly $120 at Opus-5 rates; the NLI
model costs nothing and runs locally. If NLI is confidently right on the easy
majority, the LLM only needs to see the pairs where NLI is unsure — which is
where the interesting contradictions live anyway.

The escalation threshold is **tuned on a dev split**, never eyeballed: see
`tune_escalation_threshold`. A hand-picked threshold is how you get a hybrid
that is quietly just one of its two halves.
"""

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from veritas.contracts import ClaimEdge, ClaimNode, EvidenceSpan, edge_id
from veritas.contracts.enums import Relation
from veritas.logging import get_logger
from veritas.phase2.config import Phase2Settings
from veritas.phase2.nli import NliPrediction, NliRelationClassifier

log = get_logger(__name__)

RELATIONS: tuple[Relation, ...] = ("supports", "refutes", "neutral")


@dataclass(frozen=True)
class RelationPrediction:
    """One pair's relation, with everything needed to audit the decision."""

    relation: Relation
    confidence: float
    rationale: str = ""
    decided_by: str = "nli"  # which classifier actually produced this
    escalated: bool = False
    probabilities: dict[str, float] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "relation": self.relation,
            "confidence": round(self.confidence, 6),
            "rationale": self.rationale,
            "decided_by": self.decided_by,
            "escalated": self.escalated,
            "probabilities": {k: round(v, 6) for k, v in sorted(self.probabilities.items())},
        }


class RelationClassifier(Protocol):
    name: str

    def classify(self, pairs: Sequence[tuple[str, str]]) -> list[RelationPrediction]:
        ...


# --------------------------------------------------------------------------
# (a) NLI baseline
# --------------------------------------------------------------------------


class NliClassifier:
    """Adapter putting the local NLI model behind `RelationClassifier`."""

    name = "nli"

    def __init__(self, settings: Phase2Settings) -> None:
        self._inner = NliRelationClassifier(settings)

    def classify(self, pairs: Sequence[tuple[str, str]]) -> list[RelationPrediction]:
        return [self._to_prediction(p) for p in self._inner.predict(list(pairs))]

    def raw(self, pairs: Sequence[tuple[str, str]]) -> list[NliPrediction]:
        return self._inner.predict(list(pairs))

    @staticmethod
    def _to_prediction(p: NliPrediction) -> RelationPrediction:
        return RelationPrediction(
            relation=p.relation,
            confidence=p.confidence,
            rationale="",  # NLI has no rationale; the LLM path supplies one
            decided_by="nli",
            probabilities=p.probabilities,
        )


# --------------------------------------------------------------------------
# (b) LLM classifier
# --------------------------------------------------------------------------

RELATION_SYSTEM_PROMPT = """\
You decide the logical relation between two scientific claims for a system that \
surfaces disagreement between sources rather than averaging it away. Both claims \
were extracted from real papers; neither is a question.

Return one relation:

  supports  — claim B makes claim A more likely. Same direction of effect on the \
same outcome in a compatible population. Restating A more specifically supports A.
  refutes   — the two cannot both be true as stated. Opposite direction, an \
explicit null result against a positive finding, or incompatible magnitudes for \
the same quantity in the same population.
  neutral   — different outcomes, different exposures, different populations, or \
simply unrelated. Also neutral when one claim is about study design and the other \
about a finding.

The distinction that matters most: two claims about DIFFERENT populations, doses, \
or timeframes are **neutral**, not refutes, even when they state opposite \
directions. "Reduces risk in adults over 65" and "does not reduce risk in adults \
under 50" are two compatible findings about different groups. Only call refutes \
when the claims genuinely cannot both hold.

Two claims reporting different magnitudes for the same relationship in the same \
population DO refute each other — 10% and 40% risk reduction are incompatible \
claims, not a range. Never treat them as agreement.

`rationale` must name the specific feature that decided it: the opposing verb, \
the incompatible numbers, or the differing population. A rationale that restates \
the relation without evidence is useless.
"""

RELATION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "relation": {"type": "string", "enum": list(RELATIONS)},
        "confidence": {"type": "number"},
        "rationale": {"type": "string"},
        "deciding_feature": {
            "type": "string",
            "enum": [
                "opposite_direction",
                "explicit_null_result",
                "incompatible_magnitude",
                "different_population",
                "different_dose",
                "different_timeframe",
                "different_outcome",
                "same_finding_restated",
                "unrelated",
            ],
        },
    },
    "required": ["relation", "confidence", "rationale", "deciding_feature"],
    "additionalProperties": False,
}


def build_relation_prompt(a: str, b: str, qa: dict[str, Any], qb: dict[str, Any]) -> str:
    """The user prompt. Qualifiers are shown explicitly rather than left implicit.

    Phase 1 extracted population/dose/timeframe/effect_size; putting them in
    front of the model is what lets it distinguish a scope mismatch from a
    contradiction instead of guessing from prose.
    """

    def render(q: dict[str, Any]) -> str:
        if not q:
            return "(none stated)"
        return "; ".join(f"{k}={v}" for k, v in sorted(q.items()) if v)

    return (
        f"<claim_a>\n{a}\n</claim_a>\n"
        f"<claim_a_qualifiers>{render(qa)}</claim_a_qualifiers>\n\n"
        f"<claim_b>\n{b}\n</claim_b>\n"
        f"<claim_b_qualifiers>{render(qb)}</claim_b_qualifiers>\n\n"
        "What is the relation of claim B to claim A?"
    )


class LlmRelationClassifier:
    """Structured-output LLM classifier through Phase 1's cached `LLMClient`.

    Every call is disk-cached on sha256(model+prompt+params) and written to the
    JSONL cost trace, so re-running an evaluation is free and the cost per 1k
    pairs is measured rather than estimated.
    """

    name = "llm"

    def __init__(self, client: Any, *, qualifiers: dict[str, dict[str, Any]] | None = None) -> None:
        self.client = client
        # node_id -> qualifiers, so the prompt can show scope explicitly.
        self.qualifiers = qualifiers or {}

    def classify(self, pairs: Sequence[tuple[str, str]]) -> list[RelationPrediction]:
        return [self._classify_one(a, b) for a, b in pairs]

    def classify_with_ids(
        self, pairs: Sequence[tuple[str, str, str, str]]
    ) -> list[RelationPrediction]:
        """Classify (src_id, dst_id, src_text, dst_text) so qualifiers resolve."""
        return [
            self._classify_one(
                a_text, b_text, self.qualifiers.get(a_id, {}), self.qualifiers.get(b_id, {})
            )
            for a_id, b_id, a_text, b_text in pairs
        ]

    def _classify_one(
        self,
        a: str,
        b: str,
        qa: dict[str, Any] | None = None,
        qb: dict[str, Any] | None = None,
    ) -> RelationPrediction:
        from veritas.llm.client import LLMRefusal

        try:
            response = self.client.complete(
                build_relation_prompt(a, b, qa or {}, qb or {}),
                system=RELATION_SYSTEM_PROMPT,
                stage="relation",
                json_schema=RELATION_SCHEMA,
            )
        except LLMRefusal as exc:
            # A refusal is not a neutral relation; it is an absence of a
            # judgement, and must not be silently recorded as "no conflict".
            log.warning("relation classification refused (%s)", exc.category)
            return RelationPrediction(
                relation="neutral",
                confidence=0.0,
                rationale=f"model refused: {exc.category}",
                decided_by="llm_refused",
            )

        try:
            payload = response.json()
        except json.JSONDecodeError:
            log.warning("unparseable relation JSON")
            return RelationPrediction(
                relation="neutral", confidence=0.0, rationale="unparseable", decided_by="llm_error"
            )

        relation = payload.get("relation")
        if relation not in RELATIONS:
            return RelationPrediction(
                relation="neutral",
                confidence=0.0,
                rationale="invalid relation label",
                decided_by="llm_error",
            )
        raw_confidence = payload.get("confidence", 0.5)
        confidence = (
            float(raw_confidence) if isinstance(raw_confidence, int | float) else 0.5
        )
        return RelationPrediction(
            relation=relation,
            confidence=confidence,
            rationale=str(payload.get("rationale", "")),
            decided_by="llm",
            probabilities={relation: confidence},
        )


# --------------------------------------------------------------------------
# (c) Hybrid
# --------------------------------------------------------------------------


class HybridRelationClassifier:
    """NLI first; escalate only the uncertain band to the LLM."""

    name = "hybrid"

    def __init__(
        self,
        nli: NliClassifier,
        llm: LlmRelationClassifier,
        *,
        escalate_below_margin: float,
    ) -> None:
        self.nli = nli
        self.llm = llm
        self.escalate_below_margin = escalate_below_margin

    def classify(self, pairs: Sequence[tuple[str, str]]) -> list[RelationPrediction]:
        raw = self.nli.raw(pairs)
        out: list[RelationPrediction] = [NliClassifier._to_prediction(p) for p in raw]

        escalate = [i for i, p in enumerate(raw) if p.margin < self.escalate_below_margin]
        if escalate:
            log.info(
                "escalating %d/%d pairs (%.1f%%) to the LLM",
                len(escalate),
                len(out),
                100 * len(escalate) / len(out),
            )
            decided = self.llm.classify([pairs[i] for i in escalate])
            for i, prediction in zip(escalate, decided, strict=True):
                out[i] = RelationPrediction(
                    relation=prediction.relation,
                    confidence=prediction.confidence,
                    rationale=prediction.rationale,
                    decided_by=prediction.decided_by,
                    escalated=True,
                    probabilities=prediction.probabilities,
                )
        return out


def tune_escalation_threshold(
    nli_predictions: Sequence[NliPrediction],
    gold: Sequence[Relation],
    *,
    budget_fraction: float = 0.20,
) -> tuple[float, dict[str, Any]]:
    """Pick the escalation margin on a dev split.

    Chooses the largest margin whose escalated set stays within `budget_fraction`
    of pairs, among thresholds whose *retained* NLI decisions are most accurate —
    i.e. escalate exactly the band where NLI is unreliable. Returns the threshold
    and the sweep, so the choice is auditable rather than asserted.
    """
    if len(nli_predictions) != len(gold):
        raise ValueError("predictions and gold must align")

    sweep: list[dict[str, Any]] = []
    best: tuple[float, float] | None = None
    for step in range(0, 21):
        threshold = step / 20
        escalated = [i for i, p in enumerate(nli_predictions) if p.margin < threshold]
        retained = [i for i in range(len(gold)) if i not in set(escalated)]
        if not retained:
            continue
        accuracy = sum(
            1 for i in retained if nli_predictions[i].relation == gold[i]
        ) / len(retained)
        fraction = len(escalated) / len(nli_predictions)
        sweep.append(
            {
                "threshold": threshold,
                "escalated_fraction": round(fraction, 4),
                "retained_nli_accuracy": round(accuracy, 4),
                "retained": len(retained),
            }
        )
        if fraction <= budget_fraction and (best is None or accuracy > best[1]):
            best = (threshold, accuracy)

    chosen = best[0] if best else 0.0
    return chosen, {"chosen_threshold": chosen, "budget_fraction": budget_fraction, "sweep": sweep}


# --------------------------------------------------------------------------
# Edge construction
# --------------------------------------------------------------------------


def build_edge(
    src: ClaimNode,
    dst: ClaimNode,
    prediction: RelationPrediction,
    evidence: list[EvidenceSpan],
    *,
    contradiction_type: str | None = None,
) -> ClaimEdge:
    """Turn a prediction into a contract `ClaimEdge`.

    `contradiction_type` is only set on refuting edges — the contract's own
    validator enforces that, so a typology bug surfaces as a validation error
    rather than a silently mislabelled edge.
    """
    return ClaimEdge(
        edge_id=edge_id(src.node_id, dst.node_id, prediction.relation),
        src_node_id=src.node_id,
        dst_node_id=dst.node_id,
        relation=prediction.relation,
        confidence=prediction.confidence,
        evidence=evidence,
        contradiction_type=contradiction_type if prediction.relation == "refutes" else None,
        rationale=prediction.rationale,
    )


def classify_pair(
    src: ClaimNode,
    dst: ClaimNode,
    retrieval: Any,
) -> ClaimEdge:
    """Contract-facing entry point (replaces the Phase 1 stub).

    Kept as a thin wrapper so the signature Phase 1 published still works; batch
    callers should use a `RelationClassifier` directly, since per-pair LLM calls
    forfeit batching.
    """
    from veritas.config import load_settings
    from veritas.llm.client import AnthropicLLMClient
    from veritas.phase2.config import load_phase2_settings

    p2 = load_phase2_settings()
    classifier = HybridRelationClassifier(
        NliClassifier(p2),
        LlmRelationClassifier(AnthropicLLMClient(load_settings())),
        escalate_below_margin=p2.nli_neutral_band[0],
    )
    prediction = classifier.classify([(src.canonical_text, dst.canonical_text)])[0]
    evidence = _evidence_for(src, retrieval) + _evidence_for(dst, retrieval)
    return build_edge(src, dst, prediction, evidence)


def _evidence_for(node: ClaimNode, retrieval: Any, *, limit: int = 2) -> list[EvidenceSpan]:
    """Pull evidence spans for a node via the contract's node -> claim -> span walk."""
    spans: list[EvidenceSpan] = []
    for member in node.member_raw_claim_ids[:limit]:
        try:
            spans.extend(retrieval.get_raw_claim(member).evidence)
        except KeyError:
            continue
    return spans[:limit]


__all__ = [
    "RELATIONS",
    "RELATION_SCHEMA",
    "RELATION_SYSTEM_PROMPT",
    "HybridRelationClassifier",
    "LlmRelationClassifier",
    "NliClassifier",
    "RelationClassifier",
    "RelationPrediction",
    "build_edge",
    "build_relation_prompt",
    "classify_pair",
    "tune_escalation_threshold",
]
