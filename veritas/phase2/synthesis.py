"""M5: answer synthesis that reports disagreement instead of hiding it.

The default behaviour of a RAG system handed conflicting evidence is to produce
a fluent paragraph that quietly picks one side, or worse, splits the difference.
Given "reduces risk 20%" and "reduces risk 5%", the tempting output is "reduces
risk by roughly 10-15%" — a number that appears in no source and that no author
would endorse. It reads as authoritative and is pure fabrication.

So disagreement is structural here, not stylistic. The synthesizer is handed
`ContradictionBrief` objects built deterministically from the graph, and the
answer is required to carry both positions with their own numbers attached.

`check_numeric_fidelity` then verifies this rather than trusting it. Every number
in the generated answer must trace to a source claim, and any value falling
strictly between two disputed magnitudes without appearing in either is flagged
as smoothing. That check is deterministic and runs on every answer — the prompt
asks the model not to average, and the checker measures whether it complied.
"""

import re
from dataclasses import dataclass, field
from typing import Any

from veritas.contracts import ClaimEdge, ClaimNode, EvidenceSpan
from veritas.contracts.enums import ContradictionType
from veritas.logging import get_logger

log = get_logger(__name__)

# Matches magnitudes as written in claims: 20%, 0.85, 1,200, -0.26.
_NUMBER = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?")

# Hedges that would let the model imply agreement it does not have.
SMOOTHING_PHRASES = (
    "roughly",
    "approximately",
    "on average",
    "about",
    "around",
    "generally agree",
    "broadly consistent",
    "the consensus is",
)


def numbers_in_text(text: str) -> list[float]:
    """Every numeric magnitude in a string, as floats."""
    out: list[float] = []
    for match in _NUMBER.findall(text):
        try:
            out.append(float(match.replace(",", "")))
        except ValueError:
            continue
    return out


@dataclass(frozen=True)
class Position:
    """One side of a disagreement: the claim, who says it, how strongly."""

    node_id: str
    text: str
    source_ids: tuple[str, ...]
    belief: float
    qualifiers: dict[str, str] = field(default_factory=dict)
    evidence: tuple[EvidenceSpan, ...] = ()

    @property
    def numbers(self) -> list[float]:
        stated = " ".join(str(v) for v in self.qualifiers.values())
        return numbers_in_text(f"{self.text} {stated}")

    def as_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "text": self.text,
            "source_ids": list(self.source_ids),
            "belief": round(self.belief, 4),
            "qualifiers": dict(sorted(self.qualifiers.items())),
        }


@dataclass(frozen=True)
class ContradictionBrief:
    """A disagreement the answer is obliged to report, built from the graph."""

    left: Position
    right: Position
    contradiction_type: ContradictionType | None
    rationale: str
    downgraded: bool = False
    """True for scope mismatches: report as different scopes, not as a conflict."""

    @property
    def disputed_numbers(self) -> tuple[list[float], list[float]]:
        return self.left.numbers, self.right.numbers

    def as_dict(self) -> dict[str, Any]:
        return {
            "left": self.left.as_dict(),
            "right": self.right.as_dict(),
            "contradiction_type": self.contradiction_type,
            "rationale": self.rationale,
            "downgraded": self.downgraded,
        }


@dataclass(frozen=True)
class SynthesizedAnswer:
    """An answer, the positions behind it, and what it was told to reconcile."""

    question: str
    text: str
    briefs: tuple[ContradictionBrief, ...]
    cited_node_ids: tuple[str, ...]
    reports_disagreement: bool
    decided_by: str = "llm"

    def as_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "text": self.text,
            "cited_node_ids": list(self.cited_node_ids),
            "reports_disagreement": self.reports_disagreement,
            "contradictions": [b.as_dict() for b in self.briefs],
            "decided_by": self.decided_by,
        }


def build_briefs(
    nodes: dict[str, ClaimNode],
    edges: list[ClaimEdge],
    beliefs: dict[str, float],
    typology: dict[str, tuple[ContradictionType | None, bool]] | None = None,
    *,
    evidence: dict[str, tuple[EvidenceSpan, ...]] | None = None,
) -> list[ContradictionBrief]:
    """Turn refuting edges into the briefs the synthesizer must address.

    Deterministic: same graph in, same briefs out, in a stable order. The model
    never decides *whether* there is a disagreement — only how to describe one it
    is handed.
    """
    typology = typology or {}
    evidence = evidence or {}

    def position(node_id: str) -> Position | None:
        node = nodes.get(node_id)
        if node is None:
            return None
        return Position(
            node_id=node_id,
            text=node.canonical_text,
            source_ids=tuple(node.source_ids),
            belief=beliefs.get(node_id, 0.5),
            qualifiers={k: str(v) for k, v in node.qualifiers.items() if v},
            evidence=evidence.get(node_id, ()),
        )

    briefs: list[ContradictionBrief] = []
    for edge in sorted(edges, key=lambda e: e.edge_id):
        if edge.relation != "refutes":
            continue
        left, right = position(edge.src_node_id), position(edge.dst_node_id)
        if left is None or right is None:
            continue
        contradiction_type, downgraded = typology.get(
            edge.edge_id, (edge.contradiction_type, False)
        )
        briefs.append(
            ContradictionBrief(
                left=left,
                right=right,
                contradiction_type=contradiction_type,
                rationale=edge.rationale,
                downgraded=downgraded,
            )
        )
    return briefs


SYNTHESIS_SYSTEM_PROMPT = """\
You answer research questions from a set of claims extracted from real sources. \
The claims do not always agree, and where they disagree your job is to say so \
plainly — not to resolve it, and not to paper over it.

Rules, in order of importance:

1. NEVER average or split the difference between conflicting magnitudes. If one \
source reports 20% and another reports 5%, the answer says "one trial found 20%, \
another found 5%" — never "roughly 10-15%", never "about 12%". A number that \
appears in no source is a fabrication, and inventing a middle value is the single \
worst thing you can do here.
2. Every number you write must appear verbatim in one of the claims below.
3. When claims conflict, attribute each side. Say who found what.
4. When claims differ in population, dose, or timeframe, they are NOT in conflict \
— they are findings about different things. Say that explicitly.
5. Do not assert a consensus that the claims do not show.
6. If the evidence does not answer the question, say so.

Write for a reader who wants to know the actual state of the evidence, including \
its messiness.
"""

SYNTHESIS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "answer": {"type": "string"},
        "reports_disagreement": {
            "type": "boolean",
            "description": "True if the answer explicitly states that sources disagree",
        },
        "cited_node_ids": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["answer", "reports_disagreement", "cited_node_ids"],
    "additionalProperties": False,
}


def build_synthesis_prompt(
    question: str, positions: list[Position], briefs: list[ContradictionBrief]
) -> str:
    """Render claims and their disagreements for the model.

    Conflicts are stated as facts about the corpus rather than left for the model
    to notice. A model asked to "summarize these claims" reliably smooths; a model
    handed "these two disagree, here are both magnitudes" reliably reports.
    """
    lines = [f"<question>{question}</question>", "", "<claims>"]
    for p in positions:
        quals = "; ".join(f"{k}={v}" for k, v in sorted(p.qualifiers.items())) or "(none stated)"
        lines.append(
            f'  <claim id="{p.node_id}" belief="{p.belief:.2f}">{p.text}'
            f"\n    qualifiers: {quals}"
            f"\n    sources: {', '.join(p.source_ids)}</claim>"
        )
    lines.append("</claims>")

    if briefs:
        lines += ["", "<disagreements>"]
        for brief in briefs:
            kind = brief.contradiction_type or "unclassified"
            if brief.downgraded:
                lines.append(
                    f"  <different_scope type=\"{kind}\">"
                    f"\n    {brief.left.node_id}: {brief.left.text}"
                    f"\n    {brief.right.node_id}: {brief.right.text}"
                    f"\n    NOT a conflict — {brief.rationale}"
                    f"\n    Report these as findings about different groups or conditions."
                    "\n  </different_scope>"
                )
                continue
            left_n = brief.left.numbers
            right_n = brief.right.numbers
            numeric_note = ""
            if kind == "numeric_disagreement" and left_n and right_n:
                numeric_note = (
                    f"\n    Disputed magnitudes: {left_n} vs {right_n}. "
                    "Report BOTH. Do not average them."
                )
            lines.append(
                f'  <conflict type="{kind}">'
                f"\n    {brief.left.node_id}: {brief.left.text}"
                f"\n    {brief.right.node_id}: {brief.right.text}"
                f"\n    why: {brief.rationale}{numeric_note}"
                "\n  </conflict>"
            )
        lines.append("</disagreements>")

    lines += ["", "Answer the question."]
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Numeric fidelity — the check that makes rule 1 measurable
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class FidelityReport:
    """Whether an answer invented or smoothed any numbers."""

    unsupported_numbers: tuple[float, ...]
    smoothed_values: tuple[dict[str, Any], ...]
    hedge_phrases: tuple[str, ...]
    supported_numbers: tuple[float, ...]

    @property
    def is_faithful(self) -> bool:
        return not self.unsupported_numbers and not self.smoothed_values

    def as_dict(self) -> dict[str, Any]:
        return {
            "is_faithful": self.is_faithful,
            "unsupported_numbers": list(self.unsupported_numbers),
            "smoothed_values": [dict(sorted(s.items())) for s in self.smoothed_values],
            "hedge_phrases": list(self.hedge_phrases),
            "supported_numbers": list(self.supported_numbers),
        }


def check_numeric_fidelity(
    answer_text: str,
    positions: list[Position],
    briefs: list[ContradictionBrief],
    *,
    tolerance: float = 1e-6,
) -> FidelityReport:
    """Verify every number in the answer traces to a claim, and none is a blend.

    Two distinct failures are separated because they mean different things:

      unsupported  a number appearing in no source at all — plain fabrication
      smoothed     a number strictly between two disputed magnitudes and absent
                   from both — the specific failure M5 exists to prevent

    A smoothed value is always also unsupported, but it is reported separately
    because it is the one that looks most authoritative to a reader.
    """
    supported = {n for p in positions for n in p.numbers}
    answer_numbers = numbers_in_text(answer_text)

    def is_supported(value: float) -> bool:
        return any(abs(value - s) <= tolerance for s in supported)

    unsupported = [n for n in answer_numbers if not is_supported(n)]

    smoothed: list[dict[str, Any]] = []
    for brief in briefs:
        if brief.downgraded:
            continue
        left_n, right_n = brief.disputed_numbers
        if not left_n or not right_n:
            continue
        low, high = min(left_n + right_n), max(left_n + right_n)
        if low == high:
            continue
        for value in unsupported:
            if low < value < high:
                smoothed.append(
                    {
                        "value": value,
                        "between": [low, high],
                        "left_node": brief.left.node_id,
                        "right_node": brief.right.node_id,
                    }
                )

    lowered = answer_text.lower()
    hedges = tuple(p for p in SMOOTHING_PHRASES if p in lowered)

    return FidelityReport(
        unsupported_numbers=tuple(sorted(set(unsupported))),
        # Deduplicate on the offending value, keeping the first brief that explains it.
        smoothed_values=tuple(
            {s["value"]: s for s in smoothed}.values()  # type: ignore[misc]
        ),
        hedge_phrases=hedges,
        supported_numbers=tuple(sorted(set(answer_numbers) & {round(s, 10) for s in supported})),
    )


class Synthesizer:
    """Generates an answer that must carry its disagreements."""

    def __init__(self, llm_client: Any) -> None:
        self.llm_client = llm_client

    def synthesize(
        self,
        question: str,
        positions: list[Position],
        briefs: list[ContradictionBrief],
    ) -> SynthesizedAnswer:
        import json as _json

        from veritas.llm.client import LLMRefusal

        prompt = build_synthesis_prompt(question, positions, briefs)
        try:
            response = self.llm_client.complete(
                prompt,
                system=SYNTHESIS_SYSTEM_PROMPT,
                stage="synthesis",
                json_schema=SYNTHESIS_SCHEMA,
            )
            payload = response.json()
        except (LLMRefusal, _json.JSONDecodeError, KeyError, ValueError):
            # An absent answer, not an empty one. Downstream must be able to tell
            # "the model declined" from "the evidence says nothing".
            return SynthesizedAnswer(
                question=question,
                text="",
                briefs=tuple(briefs),
                cited_node_ids=(),
                reports_disagreement=False,
                decided_by="llm_error",
            )

        cited = payload.get("cited_node_ids") or []
        known = {p.node_id for p in positions}
        return SynthesizedAnswer(
            question=question,
            text=str(payload.get("answer", "")),
            briefs=tuple(briefs),
            # Citations to nodes that were never supplied are dropped rather than
            # trusted — a fabricated node id is not a citation.
            cited_node_ids=tuple(c for c in cited if c in known),
            reports_disagreement=bool(payload.get("reports_disagreement", False)),
            decided_by="llm",
        )


__all__ = [
    "SMOOTHING_PHRASES",
    "SYNTHESIS_SCHEMA",
    "SYNTHESIS_SYSTEM_PROMPT",
    "ContradictionBrief",
    "FidelityReport",
    "Position",
    "SynthesizedAnswer",
    "Synthesizer",
    "build_briefs",
    "build_synthesis_prompt",
    "check_numeric_fidelity",
    "numbers_in_text",
]
