"""Closed vocabularies used across the contract.

Every enum is a `Literal` alias plus a runtime tuple of its members, so Phase 2
can both type-check against it and iterate it (e.g. to build a confusion matrix
over relation labels).
"""

from typing import Literal, get_args

SourceType = Literal["peer_reviewed", "preprint", "news", "blog", "gov", "other"]
SOURCE_TYPES: tuple[SourceType, ...] = get_args(SourceType)

ClaimType = Literal[
    "causal",
    "correlational",
    "quantitative",
    "definitional",
    "predictive",
    "normative",
]
CLAIM_TYPES: tuple[ClaimType, ...] = get_args(ClaimType)

Polarity = Literal["affirm", "negate"]
POLARITIES: tuple[Polarity, ...] = get_args(Polarity)

Relation = Literal["supports", "refutes", "neutral"]
RELATIONS: tuple[Relation, ...] = get_args(Relation)

ContradictionType = Literal[
    "direct_negation",
    "numeric_disagreement",
    "temporal_drift",
    "scope_mismatch",
    "methodological",
]
CONTRADICTION_TYPES: tuple[ContradictionType, ...] = get_args(ContradictionType)

__all__ = [
    "CLAIM_TYPES",
    "CONTRADICTION_TYPES",
    "POLARITIES",
    "RELATIONS",
    "SOURCE_TYPES",
    "ClaimType",
    "ContradictionType",
    "Polarity",
    "Relation",
    "SourceType",
]
