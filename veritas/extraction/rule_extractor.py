"""Deterministic, dependency-free claim extraction.

Two jobs:

  1. **Offline path.** Without Anthropic credentials the LLM extractor cannot
     run, and a pipeline that cannot produce a graph cannot be handed off. This
     extractor lets `extract -> canonicalize -> build-graph` run end to end and
     produce real artifacts from the real corpus.
  2. **Ablation baseline.** M6 needs something to compare the LLM against. A
     baseline that shares the grounding, clustering, and evaluation code isolates
     the contribution of the LLM itself rather than of the surrounding pipeline.

It is genuinely weaker than an LLM at decontextualization and atomicity, and the
measured numbers say so. It is not presented as an equivalent.
"""

import re
from typing import Any

from veritas.contracts import Document
from veritas.contracts.enums import ClaimType, Polarity
from veritas.extraction.base import CandidateClaim

# --- sentence segmentation -------------------------------------------------

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\"'\[])")

# --- claim detection -------------------------------------------------------

# A sentence must assert a relationship to be a claim. Structural verbs only —
# these are the ways findings get stated in abstracts.
_CAUSAL = re.compile(
    r"\b(reduc\w+|increas\w+|lower\w+|rais\w+|improv\w+|worsen\w+|prevent\w+|"
    r"caus\w+|induc\w+|led to|leads to|result\w* in|attenuat\w+|enhanc\w+|"
    r"decreas\w+|suppress\w+|protect\w+|mitigat\w+|elevat\w+)\b",
    re.IGNORECASE,
)
_CORRELATIONAL = re.compile(
    r"\b(associat\w+|correlat\w+|link\w+|relat\w+ to|predict\w+|risk of|"
    r"odds of|hazard|likelihood of)\b",
    re.IGNORECASE,
)
_QUANTITATIVE = re.compile(
    r"(\d+(?:\.\d+)?\s*%|\bHR\b|\bOR\b|\bRR\b|95%\s*CI|\bp\s*[<=>]|"
    r"\bmean difference\b|\bSMD\b|\bWMD\b|\bmmHg\b|\bmg/d\w*|\bIU/d\w*|\bg/d\w*)",
    re.IGNORECASE,
)
_NORMATIVE = re.compile(
    r"\b(should|must|recommend\w*|guideline\w*|advis\w+|ought to|warrant\w*)\b",
    re.IGNORECASE,
)
_PREDICTIVE = re.compile(r"\b(will|is expected to|projected to|forecast\w*)\b", re.IGNORECASE)
_DEFINITIONAL = re.compile(r"\b(is defined as|refers to|is a type of|consists of)\b", re.IGNORECASE)

_NEGATION = re.compile(
    r"\b(no significant|not significant\w*|no association|not associated|"
    r"did not|does not|do not|no effect|no difference|failed to|"
    r"was not|were not|neither|nor|no evidence of|without significant|"
    r"non-significant|unchanged)\b",
    re.IGNORECASE,
)

# Sentences describing the study rather than asserting a finding.
_METHODOLOGICAL = re.compile(
    r"^\s*(we |this (study|review|trial|analysis|paper)|the (aim|objective|purpose|"
    r"goal)|to (assess|determine|evaluate|investigate|examine|compare)|"
    r"a (systematic|randomi[sz]ed|retrospective|prospective|cross-sectional)|"
    r"participants were|patients were|data were|studies were|searches were|"
    r"we searched|methods|background|objective|introduction)",
    re.IGNORECASE,
)
_FURTHER_RESEARCH = re.compile(
    r"\b(further (research|studies|trials|work)|more research|future studies|"
    r"remains? (unclear|unknown)|warrants? further)\b",
    re.IGNORECASE,
)

# --- atomicity -------------------------------------------------------------

# Coordinators that usually join two independent assertions. Splitting on these
# is the cheap approximation of the LLM's atomicity instruction.
_SPLIT_POINTS = re.compile(
    r",?\s+\b(but|whereas|while|although|however)\b\s+|;\s+", re.IGNORECASE
)

# --- qualifiers ------------------------------------------------------------

_POPULATION = re.compile(
    r"\b((?:older |elderly |young |healthy |postmenopausal |pregnant |obese |"
    r"overweight |adult |pediatric |male |female )?"
    r"(?:adults?|children|women|men|patients|participants|infants|adolescents)"
    r"(?:\s+(?:aged|over|under|with|without)\s+[\w\s\d\-]{2,40})?)",
    re.IGNORECASE,
)
# A unit must not match a prefix of a longer token. Without the trailing
# lookahead, "HDL (MD = 1.97 mg/dL" matched "1.97 mg/d" -- a concentration
# recorded as a dose, on an intervention (time-restricted eating) that has no
# dose at all. A phantom dose is not inert: the equivalence gate blocks merges
# on dose conflict, and Phase 2's typology reads a dose difference as
# scope_mismatch, the one rule that suppresses a finding rather than surfacing
# it. Long unit forms precede their own prefixes so "5 grams" still parses.
_DOSE = re.compile(
    r"\b(\d+(?:[.,]\d+)?\s*(?:mg|mcg|µg|grams?|g|IU|mmol|mL|kcal)"
    r"(?:\s*/\s*(?:day|d|kg|week))*)(?![\w/])",
    re.IGNORECASE,
)
_TIMEFRAME = re.compile(
    r"\b(\d+(?:\.\d+)?[- ](?:day|days|week|weeks|month|months|year|years)"
    r"(?:\s+(?:follow-up|followup|intervention|period))?)",
    re.IGNORECASE,
)
# The confidence-interval label must never be mistaken for the effect estimate.
# An earlier version matched a bare percentage, so "SMD -0.26, 95% CI ..." and
# "SMD -0.30, 95% CI ..." both yielded effect_size="95%" -- identical values, so
# the qualifier-conflict gate saw no conflict and merged two numerically
# different claims. That is precisely the failure this project exists to
# prevent, and it drove the over-merge rate on high-similarity pairs to 0.78.
# The negative lookahead below is what stops it.
_EFFECT_SIZE = re.compile(
    r"((?:adjHR|aHR|aRR|aOR|HR|OR|RR|SMD|WMD|MD)\s*[:=]?\s*[-−]?\d+(?:\.\d+)?"
    r"|(?:Hedges(?:'s|')?\s*g|Cohen(?:'s|')?\s*d)\s*[)=:,]*\s*[-−]?\d+(?:\.\d+)?"
    r"|[-−]?\d+(?:\.\d+)?\s*%(?!\s*(?:CI\b|confidence))"
    r"|[-−]?\d+(?:\.\d+)?\s*mmHg)",
    re.IGNORECASE,
)
_COMPARATOR = re.compile(
    r"\b(?:compared (?:with|to)|versus|vs\.?|relative to)\s+([\w\s\-]{3,40})",
    re.IGNORECASE,
)

# --- decontextualization ---------------------------------------------------

_LEADING_REFERENCE = re.compile(
    r"^\s*(it|they|these|those|this|that|he|she|we|the (?:intervention|treatment|"
    r"supplement|group|study|trial|participants|patients))\b",
    re.IGNORECASE,
)
_TITLE_NOISE = re.compile(
    r"\s*[:\-–—].*$|\s*\((?:a|an|the)?\s*(?:systematic|narrative|"
    r"scoping|umbrella)\s+review\)|\.$",
    re.IGNORECASE,
)


def _sentence_spans(text: str) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    cursor = 0
    for match in _SENTENCE_SPLIT.finditer(text):
        spans.append((cursor, match.start()))
        cursor = match.end()
    if cursor < len(text):
        spans.append((cursor, len(text)))
    return [(s, e) for s, e in spans if e - s > 20]


def _classify(sentence: str) -> ClaimType:
    # Ordered by specificity: a sentence with both a number and a causal verb is
    # more usefully typed quantitative, since the magnitude is what gets disputed.
    if _QUANTITATIVE.search(sentence):
        return "quantitative"
    if _NORMATIVE.search(sentence):
        return "normative"
    if _CAUSAL.search(sentence):
        return "causal"
    if _CORRELATIONAL.search(sentence):
        return "correlational"
    if _PREDICTIVE.search(sentence):
        return "predictive"
    return "definitional"


def _polarity(sentence: str) -> Polarity:
    return "negate" if _NEGATION.search(sentence) else "affirm"


def _is_claim(sentence: str) -> bool:
    if len(sentence) < 40:
        return False
    if _METHODOLOGICAL.match(sentence):
        return False
    if _FURTHER_RESEARCH.search(sentence):
        return False
    return bool(
        _CAUSAL.search(sentence)
        or _CORRELATIONAL.search(sentence)
        or _QUANTITATIVE.search(sentence)
        or _NORMATIVE.search(sentence)
        or _DEFINITIONAL.search(sentence)
    )


def _extract_qualifiers(sentence: str) -> dict[str, Any]:
    qualifiers: dict[str, Any] = {}
    if (m := _POPULATION.search(sentence)) is not None:
        qualifiers["population"] = m.group(1).strip()
    if (m := _DOSE.search(sentence)) is not None:
        qualifiers["dose"] = m.group(1).strip()
    if (m := _TIMEFRAME.search(sentence)) is not None:
        qualifiers["timeframe"] = m.group(1).strip()
    if (m := _EFFECT_SIZE.search(sentence)) is not None:
        qualifiers["effect_size"] = m.group(1).strip()
    if (m := _COMPARATOR.search(sentence)) is not None:
        qualifiers["comparator"] = m.group(1).strip()
    return qualifiers


def _subject_from_title(title: str) -> str:
    """A crude noun phrase for the document's subject, used to resolve pronouns."""
    cleaned = _TITLE_NOISE.sub("", title).strip()
    words = cleaned.split()
    return " ".join(words[:6]) if words else ""


def _decontextualize(sentence: str, subject: str) -> str:
    """Replace a leading pronoun with the document subject.

    Deliberately shallow: it fixes the common "It reduced..." opener and nothing
    else. Real coreference resolution is what the LLM extractor is for, and the
    M6 ablation quantifies the gap.
    """
    if not subject:
        return sentence
    match = _LEADING_REFERENCE.match(sentence)
    if match is None:
        return sentence
    remainder = sentence[match.end() :].lstrip()
    if not remainder:
        return sentence
    return f"{subject} {remainder}"


def _atomize(sentence: str) -> list[str]:
    parts = [p.strip(" ,;") for p in _SPLIT_POINTS.split(sentence) if p]
    # The split regex yields the coordinator itself as a group; drop those and
    # any fragment too short to be a standalone assertion.
    parts = [
        p
        for p in parts
        if p and p.lower() not in {"but", "whereas", "while", "although", "however"}
        and len(p) >= 40
    ]
    return parts or [sentence]


class RuleClaimExtractor:
    """Pattern-based extractor. Deterministic: same input, same claims, always."""

    def __init__(self, *, decontextualize: bool = True, qualifiers: bool = True) -> None:
        self.decontextualize = decontextualize
        self.qualifiers = qualifiers
        suffix = "" if (decontextualize and qualifiers) else (
            f"-{'d' if decontextualize else 'nod'}{'q' if qualifiers else 'noq'}"
        )
        self.name = f"rule{suffix}"

    def extract(self, document: Document, title: str) -> list[CandidateClaim]:
        subject = _subject_from_title(title)
        candidates: list[CandidateClaim] = []

        for start, end in _sentence_spans(document.text):
            sentence = document.text[start:end].strip()
            if not _is_claim(sentence):
                continue

            for part in _atomize(sentence):
                text = part
                if self.decontextualize:
                    text = _decontextualize(text, subject)
                if not text.endswith((".", "!", "?")):
                    text = text + "."

                candidates.append(
                    CandidateClaim(
                        text=text,
                        # The quote is the whole sentence, which is always a real
                        # substring of the document, so grounding is exact even
                        # when the claim text was rewritten.
                        evidence_quote=sentence,
                        claim_type=_classify(part),
                        polarity=_polarity(part),
                        qualifiers=_extract_qualifiers(part) if self.qualifiers else {},
                        confidence=0.6,
                    )
                )
        return candidates


__all__ = ["RuleClaimExtractor"]
