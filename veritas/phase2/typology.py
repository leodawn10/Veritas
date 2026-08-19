"""M3: contradiction typology.

Plain "refutes" is not enough. Two claims can fail to agree for reasons that
demand completely different treatment downstream:

  direct_negation        one asserts what the other denies — a real conflict
  numeric_disagreement   same direction, incompatible magnitudes — a real conflict
  temporal_drift         an older finding superseded by newer evidence
  scope_mismatch         different populations/doses/timeframes — NOT a conflict
  methodological         disagreement traceable to study design

`scope_mismatch` is the one that matters most, and it is the reason this module
is mostly deterministic rather than a second LLM call. Phase 1 extracted
`population`, `dose`, and `timeframe` as structured fields; when two claims
state *different* values for one of those, the apparent contradiction is an
artifact of comparing claims about different things. A system that reports
"vitamin D reduces fractures in adults over 65" against "vitamin D does not
reduce fractures in children" as a conflict is not surfacing disagreement — it
is manufacturing it.

So classification runs structured signals first and only falls back to the LLM
when the structure is silent. Rules are cheap, deterministic, auditable, and on
exactly the cases that matter here they are also *more* reliable than prose
judgement, because the discriminating evidence is a field, not a nuance.
"""

from dataclasses import dataclass
from datetime import date
from typing import Any

from veritas.contracts import ClaimNode, Source
from veritas.contracts.enums import ContradictionType
from veritas.logging import get_logger
from veritas.phase2.candidates import CONFLICT_KEYS, qualifiers_conflict
from veritas.phase2.nodeindex import NodeFacts, numbers_in

log = get_logger(__name__)

# Qualifier keys whose disagreement means the two claims are about different
# things (scope), as opposed to disagreeing about the same thing (magnitude).
SCOPE_KEYS = ("population", "dose", "timeframe")

# Years between publications before the newer one is treated as potentially
# superseding rather than merely disagreeing. Deliberately generous: a two-year
# gap in nutrition science is not supersession, it is two contemporaneous
# studies.
TEMPORAL_DRIFT_YEARS = 5

# Source types whose disagreement is more plausibly explained by study design
# than by a genuine factual conflict.
_RIGOR_RANK = {
    "peer_reviewed": 3,
    "gov": 3,
    "preprint": 2,
    "news": 1,
    "blog": 1,
    "other": 1,
}


@dataclass(frozen=True)
class TypologyResult:
    """A contradiction type plus why, and whether it downgrades the conflict."""

    contradiction_type: ContradictionType | None
    rationale: str
    decided_by: str
    downgraded: bool = False
    """True when the apparent conflict is NOT a real disagreement.

    Set for `scope_mismatch`: the pair should be reported as compatible findings
    about different things, not as a contradiction.
    """


def _published(source_ids: tuple[str, ...] | list[str], sources: dict[str, Source]) -> date | None:
    """Earliest publication date among a node's sources."""
    dates = [
        sources[sid].published_at
        for sid in source_ids
        if sid in sources and sources[sid].published_at is not None
    ]
    return min(dates) if dates else None


def _rigor(source_ids: tuple[str, ...] | list[str], sources: dict[str, Source]) -> int:
    ranks = [_RIGOR_RANK.get(sources[sid].source_type, 1) for sid in source_ids if sid in sources]
    return max(ranks) if ranks else 1


def _same_direction(a: str, b: str) -> bool:
    """Rough check that two claims assert change in the same direction.

    Used only to separate `numeric_disagreement` (same direction, different
    magnitude) from `direct_negation` (opposite direction).
    """
    down = ("reduc", "lower", "decreas", "declin", "less", "attenuat", "prevent", "protect")
    up = ("increas", "rais", "higher", "greater", "elevat", "more", "worsen")
    a_l, b_l = a.lower(), b.lower()
    a_down, a_up = any(w in a_l for w in down), any(w in a_l for w in up)
    b_down, b_up = any(w in b_l for w in down), any(w in b_l for w in up)
    if not (a_down or a_up) or not (b_down or b_up):
        return False
    return (a_down and b_down) or (a_up and b_up)


def classify_contradiction(
    a: NodeFacts,
    b: NodeFacts,
    sources: dict[str, Source],
) -> TypologyResult:
    """Type a refuting pair using structured signals only.

    Returns `contradiction_type=None` with `decided_by="undetermined"` when the
    structure is silent, which is the signal for an LLM fallback.
    """
    # 1. Scope mismatch first. This is a *downgrade*, and running it first means
    #    a pair that looks like a numeric conflict but is about two different
    #    populations is never reported as a conflict.
    scope_conflict = next(
        (k for k in SCOPE_KEYS if qualifiers_conflict(
            {k: a.qualifiers.get(k)}, {k: b.qualifiers.get(k)}
        )),
        None,
    )
    if scope_conflict is not None:
        return TypologyResult(
            contradiction_type="scope_mismatch",
            rationale=(
                f"claims differ in {scope_conflict}: "
                f"{a.qualifiers.get(scope_conflict)!r} vs {b.qualifiers.get(scope_conflict)!r}; "
                f"these are compatible findings about different things, not a conflict"
            ),
            decided_by="rule:scope",
            downgraded=True,
        )

    # 2. Numeric disagreement: same scope, same direction, different magnitude.
    a_effect, b_effect = a.qualifiers.get("effect_size"), b.qualifiers.get("effect_size")
    if a_effect and b_effect and numbers_in(str(a_effect)) != numbers_in(str(b_effect)):
        direction = _same_direction(a.text, b.text)
        return TypologyResult(
            contradiction_type="numeric_disagreement",
            rationale=(
                f"same population, incompatible magnitudes: {a_effect!r} vs {b_effect!r}"
                + ("" if direction else " (direction not established from text)")
            ),
            decided_by="rule:effect_size",
        )

    # 3. Direct negation: one asserts, the other denies.
    if a.polarity != b.polarity and "mixed" not in (a.polarity, b.polarity):
        return TypologyResult(
            contradiction_type="direct_negation",
            rationale="one claim affirms the relationship the other denies",
            decided_by="rule:polarity",
        )

    # 4. Temporal drift: a large publication gap, newer evidence superseding.
    a_date, b_date = _published(a.source_ids, sources), _published(b.source_ids, sources)
    if a_date and b_date:
        gap = abs((a_date - b_date).days) / 365.25
        if gap >= TEMPORAL_DRIFT_YEARS:
            older, newer = sorted([a_date, b_date])
            return TypologyResult(
                contradiction_type="temporal_drift",
                rationale=(
                    f"{gap:.1f} years apart ({older.year} vs {newer.year}); the later "
                    f"finding may supersede rather than contradict the earlier one"
                ),
                decided_by="rule:recency",
            )

    # 5. Methodological: rigor mismatch between the sources.
    a_rigor, b_rigor = _rigor(a.source_ids, sources), _rigor(b.source_ids, sources)
    if abs(a_rigor - b_rigor) >= 2:
        return TypologyResult(
            contradiction_type="methodological",
            rationale=(
                "the disagreement tracks a difference in study rigor between the "
                "two sources rather than a settled factual conflict"
            ),
            decided_by="rule:rigor",
        )

    return TypologyResult(
        contradiction_type=None,
        rationale="structured signals are silent; needs adjudication",
        decided_by="undetermined",
    )


TYPOLOGY_SYSTEM_PROMPT = """\
You classify WHY two scientific claims disagree. The relation is already known \
to be a conflict; your job is the kind of conflict.

  direct_negation        one asserts exactly what the other denies
  numeric_disagreement   same direction of effect, incompatible magnitudes
  temporal_drift         an older finding superseded by newer evidence
  scope_mismatch         the claims are about different populations, doses, or \
timeframes, and only LOOK contradictory
  methodological         the disagreement is traceable to study design

Choose `scope_mismatch` whenever the two claims are about genuinely different \
groups or conditions. Reporting a scope mismatch as a real contradiction is the \
worst error available here: it manufactures disagreement that does not exist and \
destroys the reader's trust in the ones that do.
"""

TYPOLOGY_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "contradiction_type": {
            "type": "string",
            "enum": [
                "direct_negation",
                "numeric_disagreement",
                "temporal_drift",
                "scope_mismatch",
                "methodological",
            ],
        },
        "rationale": {"type": "string"},
        "is_real_conflict": {
            "type": "boolean",
            "description": "False when the claims are compatible and only appear to conflict",
        },
    },
    "required": ["contradiction_type", "rationale", "is_real_conflict"],
    "additionalProperties": False,
}


class ContradictionTyper:
    """Rules first, LLM only when the structured signals are silent."""

    def __init__(self, sources: dict[str, Source], llm_client: Any | None = None) -> None:
        self.sources = sources
        self.llm_client = llm_client

    def classify(self, a: NodeFacts, b: NodeFacts) -> TypologyResult:
        result = classify_contradiction(a, b, self.sources)
        if result.contradiction_type is not None or self.llm_client is None:
            return result
        return self._ask_llm(a, b)

    def _ask_llm(self, a: NodeFacts, b: NodeFacts) -> TypologyResult:
        import json as _json

        from veritas.llm.client import LLMRefusal

        def render(q: dict[str, Any]) -> str:
            return "; ".join(f"{k}={v}" for k, v in sorted(q.items()) if v) or "(none stated)"

        prompt = (
            f"<claim_a>{a.text}</claim_a>\n"
            f"<claim_a_qualifiers>{render(a.qualifiers)}</claim_a_qualifiers>\n\n"
            f"<claim_b>{b.text}</claim_b>\n"
            f"<claim_b_qualifiers>{render(b.qualifiers)}</claim_b_qualifiers>\n\n"
            "Why do these disagree?"
        )
        try:
            response = self.llm_client.complete(
                prompt,
                system=TYPOLOGY_SYSTEM_PROMPT,
                stage="typology",
                json_schema=TYPOLOGY_SCHEMA,
            )
            payload = response.json()
        except (LLMRefusal, _json.JSONDecodeError, KeyError):
            return TypologyResult(None, "adjudication unavailable", "llm_error")

        contradiction_type = payload.get("contradiction_type")
        if contradiction_type not in {
            "direct_negation",
            "numeric_disagreement",
            "temporal_drift",
            "scope_mismatch",
            "methodological",
        }:
            return TypologyResult(None, "invalid type from model", "llm_error")
        return TypologyResult(
            contradiction_type=contradiction_type,
            rationale=str(payload.get("rationale", "")),
            decided_by="llm",
            downgraded=not bool(payload.get("is_real_conflict", True)),
        )


def downgrade_summary(results: list[TypologyResult]) -> dict[str, Any]:
    """How often apparent conflicts were correctly downgraded — the M3 metric."""
    total = len(results)
    by_type: dict[str, int] = {}
    for r in results:
        key = r.contradiction_type or "undetermined"
        by_type[key] = by_type.get(key, 0) + 1
    downgraded = sum(1 for r in results if r.downgraded)
    return {
        "typed": total,
        "by_type": dict(sorted(by_type.items())),
        "downgraded": downgraded,
        "downgrade_rate": round(downgraded / total, 4) if total else 0.0,
        "undetermined": by_type.get("undetermined", 0),
        "decided_by": {
            k: sum(1 for r in results if r.decided_by == k)
            for k in sorted({r.decided_by for r in results})
        },
    }


def node_facts_from(node: ClaimNode, polarity: str, topic: str | None) -> NodeFacts:
    """Adapter for callers holding a `ClaimNode` rather than a `NodeFacts`."""
    from veritas.phase2.nodeindex import is_fragment, salient_terms

    return NodeFacts(
        node_id=node.node_id,
        text=node.canonical_text,
        claim_type=node.claim_type,
        polarity=polarity,
        topic=topic,
        source_ids=tuple(node.source_ids),
        qualifiers=dict(node.qualifiers),
        numbers=numbers_in(node.canonical_text),
        terms=salient_terms(node.canonical_text),
        is_fragment=is_fragment(node.canonical_text),
    )


__all__ = [
    "CONFLICT_KEYS",
    "SCOPE_KEYS",
    "TEMPORAL_DRIFT_YEARS",
    "TYPOLOGY_SCHEMA",
    "TYPOLOGY_SYSTEM_PROMPT",
    "ContradictionTyper",
    "TypologyResult",
    "classify_contradiction",
    "downgrade_summary",
    "node_facts_from",
]
