"""M7: calibrated abstention — knowing when not to answer.

Abstention is only useful if the confidence driving it is calibrated. On raw
overconfident scores a 0.7 threshold abstains on almost nothing and the system
answers confidently right up to the point it is wrong; that is worse than not
abstaining at all, because it advertises reliability it does not have.

So the threshold is selected on *calibrated* confidence, on a held-out split,
against an explicit target risk. Confidence combines three signals that fail
independently:

  evidence   how much usable evidence the answer actually rests on
  agreement  whether the sources conflict — unresolved conflict is a reason for
             the system to be less sure, not more
  support    the verifier's own per-sentence verdicts

The three are separate because they catch different failures. Plenty of evidence
that all disagrees should not read as confidence, and neither should a fluent
answer built on one weak citation.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np

from veritas.logging import get_logger
from veritas.phase2.calibration import Calibrator, risk_coverage_curve
from veritas.phase2.synthesis import ContradictionBrief
from veritas.phase2.verification import VerificationReport

log = get_logger(__name__)

# Weights over the three signals. Support dominates: a verifier saying the
# sentences are unsupported is more informative than any amount of evidence.
CONFIDENCE_WEIGHTS = {"support": 0.5, "evidence": 0.3, "agreement": 0.2}

# Evidence count past which more citations stop increasing confidence.
EVIDENCE_SATURATION = 4

DEFAULT_TARGET_RISK = 0.10


@dataclass(frozen=True)
class ConfidenceSignals:
    """The three components, kept separate so an abstention can be explained."""

    support: float
    evidence: float
    agreement: float

    @property
    def confidence(self) -> float:
        return round(
            CONFIDENCE_WEIGHTS["support"] * self.support
            + CONFIDENCE_WEIGHTS["evidence"] * self.evidence
            + CONFIDENCE_WEIGHTS["agreement"] * self.agreement,
            6,
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "support": round(self.support, 6),
            "evidence": round(self.evidence, 6),
            "agreement": round(self.agreement, 6),
            "confidence": self.confidence,
        }


@dataclass(frozen=True)
class AbstentionDecision:
    """Whether to answer, and the reasoning a user can inspect."""

    abstain: bool
    confidence: float
    calibrated_confidence: float
    threshold: float
    signals: ConfidenceSignals
    reason: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "abstain": self.abstain,
            "confidence": round(self.confidence, 6),
            "calibrated_confidence": round(self.calibrated_confidence, 6),
            "threshold": round(self.threshold, 6),
            "reason": self.reason,
            "signals": self.signals.as_dict(),
        }


def compute_signals(
    report: VerificationReport,
    briefs: list[ContradictionBrief],
    evidence_count: int,
) -> ConfidenceSignals:
    """Derive the three confidence signals from what the pipeline produced."""
    support = (
        (report.checked - report.hallucinated) / report.checked if report.checked else 0.0
    )
    evidence = min(1.0, evidence_count / EVIDENCE_SATURATION)

    # A downgraded brief is a scope mismatch — compatible findings about
    # different things. It should not reduce confidence, because nothing is
    # actually in dispute.
    real_conflicts = [b for b in briefs if not b.downgraded]
    agreement = 1.0 if not real_conflicts else 1.0 / (1.0 + len(real_conflicts))

    return ConfidenceSignals(support=support, evidence=evidence, agreement=agreement)


def tune_threshold(
    confidences: np.ndarray,
    correct: np.ndarray,
    *,
    target_risk: float = DEFAULT_TARGET_RISK,
) -> dict[str, Any]:
    """Pick the threshold giving maximum coverage at or below `target_risk`.

    Chosen on a dev split, not hardcoded: the right cutoff depends on the score
    distribution, and a constant copied from a paper is a guess about someone
    else's data. When no threshold reaches the target, the most conservative one
    is returned and the shortfall is reported rather than hidden.
    """
    curve = risk_coverage_curve(confidences, correct)
    if not curve:
        return {
            "threshold": 1.0,
            "achieved_risk": 0.0,
            "coverage": 0.0,
            "target_risk": target_risk,
            "target_met": False,
            "curve": [],
        }

    feasible = [point for point in curve if point["risk"] <= target_risk]
    best = max(feasible, key=lambda p: p["coverage"]) if feasible else curve[0]
    return {
        "threshold": best["threshold"],
        "achieved_risk": best["risk"],
        "coverage": best["coverage"],
        "target_risk": target_risk,
        "target_met": bool(feasible),
        "curve": curve,
    }


def should_abstain(
    report: VerificationReport,
    briefs: list[ContradictionBrief],
    evidence_count: int,
    threshold: float,
    calibrator: Calibrator | None = None,
) -> AbstentionDecision:
    """Decide whether to answer, on calibrated confidence."""
    signals = compute_signals(report, briefs, evidence_count)
    raw = signals.confidence
    calibrated = (
        float(calibrator.transform(np.array([raw]))[0]) if calibrator is not None else raw
    )

    abstain = calibrated < threshold
    if not abstain:
        reason = f"calibrated confidence {calibrated:.2f} meets the {threshold:.2f} threshold"
    else:
        # Name the weakest signal — "I am not confident" is not an explanation.
        weakest = min(
            (("verifier support", signals.support),
             ("evidence coverage", signals.evidence),
             ("source agreement", signals.agreement)),
            key=lambda pair: pair[1],
        )[0]
        reason = (
            f"calibrated confidence {calibrated:.2f} is below the {threshold:.2f} "
            f"threshold; weakest signal is {weakest}"
        )

    return AbstentionDecision(
        abstain=abstain,
        confidence=raw,
        calibrated_confidence=round(calibrated, 6),
        threshold=threshold,
        signals=signals,
        reason=reason,
    )


__all__ = [
    "CONFIDENCE_WEIGHTS",
    "DEFAULT_TARGET_RISK",
    "EVIDENCE_SATURATION",
    "AbstentionDecision",
    "ConfidenceSignals",
    "compute_signals",
    "should_abstain",
    "tune_threshold",
]
