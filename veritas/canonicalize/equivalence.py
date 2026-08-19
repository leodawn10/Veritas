"""Pairwise claim-equivalence decision.

This module is where VERITAS either works or quietly defeats itself. Clustering
that is too eager merges "reduces fracture risk by 10%" with "reduces fracture
risk by 40%" into one node, and the disagreement Phase 2 exists to surface stops
existing — not as a wrong answer, but as an *absent* one, which is much harder to
notice.

So equivalence is a conjunction of hard gates, and similarity is only the last
one. Any single conflicting qualifier blocks the merge regardless of how similar
the sentences look, because embedding similarity is exactly the signal that
cannot tell 10% from 40%.
"""

import re
from dataclasses import dataclass
from typing import Any

from veritas.contracts import RawClaim

# Qualifiers whose disagreement means the claims are about different things.
# `comparator` and `measurement` are excluded: they are frequently phrased
# differently for the same underlying quantity ("placebo" vs "control"), so
# gating on them would over-split.
CONFLICTING_QUALIFIERS = ("effect_size", "population", "dose", "timeframe")

_NUMBER = re.compile(r"[-−]?\d+(?:\.\d+)?")
_ARTICLES = re.compile(r"\b(the|a|an|of|in|with|among|for)\b")
_NON_WORD = re.compile(r"[^\w\s.%-]")


@dataclass(frozen=True)
class EquivalenceDecision:
    equivalent: bool
    reason: str
    similarity: float = 0.0


def _normalize_text(value: str) -> str:
    value = value.lower().strip()
    value = _NON_WORD.sub(" ", value)
    value = _ARTICLES.sub(" ", value)
    return " ".join(value.split())


def _numbers_in(value: str) -> list[float]:
    out: list[float] = []
    for token in _NUMBER.findall(value):
        try:
            out.append(float(token.replace("−", "-")))
        except ValueError:
            continue
    return out


def qualifiers_conflict(a: dict[str, Any], b: dict[str, Any]) -> str | None:
    """Return the name of the first conflicting qualifier, or None.

    A qualifier present on only one side is NOT a conflict — abstracts routinely
    omit a population that is obvious in context, and treating an omission as
    disagreement would over-split badly. Only two *stated* and *different* values
    block a merge.
    """
    for key in CONFLICTING_QUALIFIERS:
        left, right = a.get(key), b.get(key)
        if not left or not right:
            continue
        left_s, right_s = str(left), str(right)

        left_numbers, right_numbers = _numbers_in(left_s), _numbers_in(right_s)
        if left_numbers and right_numbers:
            # Numbers are the decisive signal: "10%" vs "40%" is a different
            # claim even though the surrounding words are identical.
            if left_numbers != right_numbers:
                return key
            continue

        left_n, right_n = _normalize_text(left_s), _normalize_text(right_s)
        if not left_n or not right_n:
            continue
        # Substring containment tolerates "adults" vs "adults over 65" being
        # phrased at different granularity; genuinely different populations
        # ("adults" vs "children") share no containment and conflict.
        if left_n != right_n and left_n not in right_n and right_n not in left_n:
            return key
    return None


def decide(
    a: RawClaim, b: RawClaim, similarity: float, *, threshold: float
) -> EquivalenceDecision:
    """Decide whether two raw claims assert the same thing.

    Order matters: the cheap, decisive gates run before the fuzzy one, so a
    merge is never justified by similarity alone.
    """
    if a.polarity != b.polarity:
        # "X reduces risk" and "X does not reduce risk" are maximally similar as
        # sentences and are the single most important pair to keep apart.
        return EquivalenceDecision(False, "polarity_differs", similarity)

    if a.claim_type != b.claim_type:
        return EquivalenceDecision(False, "claim_type_differs", similarity)

    conflict = qualifiers_conflict(a.qualifiers, b.qualifiers)
    if conflict is not None:
        return EquivalenceDecision(False, f"qualifier_conflict:{conflict}", similarity)

    if similarity < threshold:
        return EquivalenceDecision(False, "below_similarity_threshold", similarity)

    return EquivalenceDecision(True, "equivalent", similarity)


__all__ = [
    "CONFLICTING_QUALIFIERS",
    "EquivalenceDecision",
    "decide",
    "qualifiers_conflict",
]
