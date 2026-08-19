"""The claim-extraction prompt and its output schema.

The prompt is engineered around the three properties that make a claim usable
downstream, and each is stated with the failure it prevents rather than as an
abstract instruction:

  ATOMICITY            one assertion per claim, so a contradiction can be
                       localized to the thing actually disputed
  DECONTEXTUALIZATION  no pronouns or bare "the intervention", so Phase 2 can
                       compare two claims from different papers without either
                       parent document
  SPAN GROUNDING       a verbatim quote, so the claim can be re-verified against
                       the source rather than trusted

The `qualifiers` block carries the most load. Two claims that disagree
numerically are a real contradiction; two claims that differ in population are a
scope mismatch and must not be reported as disagreement. That distinction is
only possible if the population, dose, timeframe, and effect size are captured at
extraction time.

`DECONTEXTUALIZATION_BLOCK` and `QUALIFIER_BLOCK` are separable so the M6
ablation can remove exactly one instruction and measure its contribution.
"""

from typing import Any

SYSTEM_PROMPT_CORE = """\
You extract atomic, verifiable claims from scientific abstracts for a system \
that surfaces disagreement between sources. Downstream code re-checks every \
claim against the source text, so a claim you cannot ground in a verbatim quote \
is worse than no claim at all.

Extract only assertions the document itself makes about the world. Do not \
extract background statements the authors attribute to other work, study \
descriptions ("we conducted a randomized trial"), or calls for further research.

ATOMICITY. One assertion per claim. Split any sentence that asserts more than \
one thing:
  "Vitamin D reduced fractures in older adults but not in younger adults"
  -> "Vitamin D supplementation reduces fracture risk in adults over 65."
  -> "Vitamin D supplementation does not reduce fracture risk in adults under 65."
A claim joined by "and", "but", "whereas", or a semicolon is usually two claims.

SPAN GROUNDING. Every claim carries `evidence_quote`: a span copied EXACTLY from \
the document, character for character, long enough to establish the claim on its \
own (typically one sentence). Do not paraphrase, normalize punctuation, fix \
typos, or join text from different parts of the document. If you cannot quote \
the document verbatim, omit the claim.

CLASSIFICATION.
  claim_type: causal (X causes/reduces/increases Y), correlational (X is \
associated with Y), quantitative (a specific magnitude is asserted), \
definitional, predictive, or normative (what someone should do).
  polarity: "affirm" if the document asserts the relationship holds, "negate" if \
it asserts it does not hold ("no significant effect", "was not associated with").
A null finding is a claim with polarity "negate", not a missing claim -- null \
results are exactly where sources disagree.
"""

DECONTEXTUALIZATION_BLOCK = """\

DECONTEXTUALIZATION. Each claim must stand alone, understandable by a reader who \
has never seen this document. Resolve every pronoun and elliptical reference \
against the document:
  "It reduced their risk substantially"
  -> "Atorvastatin reduced cardiovascular risk in adults with type 2 diabetes."
Replace "the intervention", "this supplement", "the group", "these patients" \
with what they actually refer to. Never write "the study", "the trial", "the \
authors", or "we" in a claim.
"""

QUALIFIER_BLOCK = """\

QUALIFIERS. Populate `qualifiers` with the scope conditions stated in the \
document. This is how the system tells a real contradiction from two findings \
about different things, so record what is stated and omit what is not -- never \
guess:
  population   who the claim is about ("adults over 65", "postmenopausal women")
  dose         amount and frequency ("2000 IU/day", "3 g/day EPA")
  timeframe    duration or follow-up ("12 weeks", "5-year follow-up")
  effect_size  the magnitude with its units ("10% relative risk reduction", \
"HR 0.87", "-2.4 mmHg")
  comparator   what it was compared against ("placebo", "low-fat diet")
  measurement  the outcome measured ("incident hip fracture", "HbA1c")
Two claims that differ only in a qualifier are DIFFERENT claims. \
"reduces risk by 10%" and "reduces risk by 40%" must both keep their effect_size.
"""

OUTPUT_BLOCK = """\

Return JSON only. Extract 3-12 claims for a typical abstract; extract fewer \
rather than padding with restatements or background.
"""


def build_system_prompt(
    *, decontextualize: bool = True, qualifiers: bool = True
) -> str:
    """Assemble the system prompt. Flags exist so M6 can ablate each instruction."""
    parts = [SYSTEM_PROMPT_CORE]
    if decontextualize:
        parts.append(DECONTEXTUALIZATION_BLOCK)
    if qualifiers:
        parts.append(QUALIFIER_BLOCK)
    parts.append(OUTPUT_BLOCK)
    return "".join(parts)


CLAIM_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "claims": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "text": {
                        "type": "string",
                        "description": "The atomic, standalone claim.",
                    },
                    "evidence_quote": {
                        "type": "string",
                        "description": "Verbatim span copied from the document.",
                    },
                    "claim_type": {
                        "type": "string",
                        "enum": [
                            "causal",
                            "correlational",
                            "quantitative",
                            "definitional",
                            "predictive",
                            "normative",
                        ],
                    },
                    "polarity": {"type": "string", "enum": ["affirm", "negate"]},
                    "qualifiers": {
                        "type": "object",
                        "properties": {
                            "population": {"type": "string"},
                            "dose": {"type": "string"},
                            "timeframe": {"type": "string"},
                            "effect_size": {"type": "string"},
                            "comparator": {"type": "string"},
                            "measurement": {"type": "string"},
                        },
                        "additionalProperties": False,
                    },
                    "confidence": {"type": "number"},
                },
                "required": [
                    "text",
                    "evidence_quote",
                    "claim_type",
                    "polarity",
                    "qualifiers",
                    "confidence",
                ],
                "additionalProperties": False,
            },
        }
    },
    "required": ["claims"],
    "additionalProperties": False,
}


def build_user_prompt(title: str, text: str) -> str:
    return (
        f"Extract claims from this document.\n\n"
        f"<document title={title!r}>\n{text}\n</document>"
    )


__all__ = [
    "CLAIM_SCHEMA",
    "DECONTEXTUALIZATION_BLOCK",
    "OUTPUT_BLOCK",
    "QUALIFIER_BLOCK",
    "SYSTEM_PROMPT_CORE",
    "build_system_prompt",
    "build_user_prompt",
]
