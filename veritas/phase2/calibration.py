"""M7: calibration — making a confidence score mean what it says.

A raw model score of 0.9 does not mean "right 90% of the time". Neural
classifiers are systematically overconfident, so an abstention threshold set on
uncalibrated scores abstains on the wrong cases. Calibration fits a monotone map
from score to observed accuracy on held-out data, after which 0.9 does mean 90%.

Two methods, because they fail differently:

  temperature scaling   one parameter, fitted by minimizing NLL. Cannot overfit,
                        preserves the ranking exactly, so accuracy is unchanged.
                        Weak when miscalibration is not a uniform sharpening.
  isotonic regression   non-parametric, fits any monotone distortion, and will
                        happily overfit a small calibration set into a step
                        function that generalizes badly.

Both are fitted here and reported side by side; picking one without measuring on
a held-out split is guessing.

Deliberately NumPy-only. Calibration on a few thousand points is a small
optimization, and pulling in a heavyweight dependency for it would add install
cost and a version pin for no gain.
"""

import math
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from veritas.logging import get_logger

log = get_logger(__name__)

DEFAULT_ECE_BINS = 10


class Calibrator(Protocol):
    """A fitted map from raw confidence to calibrated probability."""

    name: str

    def transform(self, scores: np.ndarray) -> np.ndarray: ...


@dataclass(frozen=True)
class TemperatureScaler:
    """Single-parameter calibration: p' = sigmoid(logit(p) / T).

    T > 1 softens overconfident scores, T < 1 sharpens underconfident ones.
    Monotone, so it never changes which answer ranks highest — only how sure the
    system claims to be.
    """

    temperature: float
    name: str = "temperature"

    def transform(self, scores: np.ndarray) -> np.ndarray:
        logits = _logit(np.asarray(scores, dtype=float))
        return _sigmoid(logits / self.temperature)

    def as_dict(self) -> dict[str, Any]:
        return {"method": self.name, "temperature": round(self.temperature, 6)}


@dataclass(frozen=True)
class IsotonicCalibrator:
    """Non-parametric monotone calibration via pool-adjacent-violators."""

    thresholds: tuple[float, ...]
    values: tuple[float, ...]
    name: str = "isotonic"

    def transform(self, scores: np.ndarray) -> np.ndarray:
        if not self.thresholds:
            return np.asarray(scores, dtype=float)
        return np.interp(
            np.asarray(scores, dtype=float),
            np.asarray(self.thresholds),
            np.asarray(self.values),
        )

    def as_dict(self) -> dict[str, Any]:
        return {"method": self.name, "knots": len(self.thresholds)}


def _clip(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    return np.clip(p, eps, 1.0 - eps)


def _logit(p: np.ndarray) -> np.ndarray:
    p = _clip(p)
    return np.log(p / (1.0 - p))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def fit_temperature(
    scores: np.ndarray, correct: np.ndarray, *, max_iter: int = 200
) -> TemperatureScaler:
    """Fit T by minimizing negative log-likelihood via ternary search.

    NLL in T is unimodal, so ternary search converges reliably without gradients
    or a torch dependency. 200 iterations narrows the bracket far below the
    precision that matters for a calibration curve.
    """
    scores = np.asarray(scores, dtype=float)
    correct = np.asarray(correct, dtype=float)
    if scores.size == 0:
        return TemperatureScaler(1.0)
    logits = _logit(scores)

    def nll(temperature: float) -> float:
        p = _clip(_sigmoid(logits / temperature))
        return float(-np.mean(correct * np.log(p) + (1 - correct) * np.log(1 - p)))

    low, high = 0.05, 10.0
    for _ in range(max_iter):
        m1 = low + (high - low) / 3
        m2 = high - (high - low) / 3
        if nll(m1) < nll(m2):
            high = m2
        else:
            low = m1
    return TemperatureScaler(round((low + high) / 2, 6))


def fit_isotonic(scores: np.ndarray, correct: np.ndarray) -> IsotonicCalibrator:
    """Pool-adjacent-violators isotonic regression."""
    scores = np.asarray(scores, dtype=float)
    correct = np.asarray(correct, dtype=float)
    if scores.size == 0:
        return IsotonicCalibrator((), ())

    order = np.argsort(scores, kind="stable")
    x, y = scores[order], correct[order]

    # PAVA: walk left to right, merging any block that violates monotonicity.
    values: list[float] = []
    weights: list[float] = []
    for value in y:
        values.append(float(value))
        weights.append(1.0)
        while len(values) > 1 and values[-2] > values[-1]:
            w = weights[-2] + weights[-1]
            merged = (values[-2] * weights[-2] + values[-1] * weights[-1]) / w
            values[-2:] = [merged]
            weights[-2:] = [w]

    fitted: list[float] = []
    for value, weight in zip(values, weights, strict=True):
        fitted.extend([value] * int(weight))

    # Collapse duplicate x so np.interp gets a strictly increasing grid.
    knots_x: list[float] = []
    knots_y: list[float] = []
    for xi, yi in zip(x, fitted, strict=True):
        if knots_x and math.isclose(knots_x[-1], float(xi)):
            knots_y[-1] = float(yi)
            continue
        knots_x.append(float(xi))
        knots_y.append(float(yi))
    return IsotonicCalibrator(tuple(knots_x), tuple(knots_y))


# --------------------------------------------------------------------------
# Calibration metrics
# --------------------------------------------------------------------------


def expected_calibration_error(
    scores: np.ndarray, correct: np.ndarray, *, bins: int = DEFAULT_ECE_BINS
) -> float:
    """ECE: mean |confidence - accuracy| across equal-width confidence bins.

    Weighted by bin population, so a sparsely-populated extreme bin cannot
    dominate the number.
    """
    scores = np.asarray(scores, dtype=float)
    correct = np.asarray(correct, dtype=float)
    if scores.size == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = 0.0
    for i in range(bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (scores > lo) & (scores <= hi) if i else (scores >= lo) & (scores <= hi)
        if not mask.any():
            continue
        total += (mask.sum() / scores.size) * abs(correct[mask].mean() - scores[mask].mean())
    return round(float(total), 6)


def reliability_diagram(
    scores: np.ndarray, correct: np.ndarray, *, bins: int = DEFAULT_ECE_BINS
) -> list[dict[str, Any]]:
    """Per-bin confidence vs accuracy — the data behind the reliability plot."""
    scores = np.asarray(scores, dtype=float)
    correct = np.asarray(correct, dtype=float)
    edges = np.linspace(0.0, 1.0, bins + 1)
    rows: list[dict[str, Any]] = []
    for i in range(bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (scores > lo) & (scores <= hi) if i else (scores >= lo) & (scores <= hi)
        rows.append(
            {
                "bin_lower": round(float(lo), 4),
                "bin_upper": round(float(hi), 4),
                "count": int(mask.sum()),
                "mean_confidence": round(float(scores[mask].mean()), 6) if mask.any() else None,
                "accuracy": round(float(correct[mask].mean()), 6) if mask.any() else None,
            }
        )
    return rows


def risk_coverage_curve(
    scores: np.ndarray, correct: np.ndarray
) -> list[dict[str, float]]:
    """Risk (error rate) as a function of coverage, answering most-confident first.

    A useful confidence score produces a curve that rises with coverage: the
    answers it is surest about should be the ones it gets right.
    """
    scores = np.asarray(scores, dtype=float)
    correct = np.asarray(correct, dtype=float)
    if scores.size == 0:
        return []
    order = np.argsort(-scores, kind="stable")
    ranked = correct[order]
    errors = np.cumsum(1.0 - ranked)
    n = ranked.size
    return [
        {
            "coverage": round((i + 1) / n, 6),
            "risk": round(float(errors[i] / (i + 1)), 6),
            "threshold": round(float(scores[order][i]), 6),
        }
        for i in range(n)
    ]


def aurc(scores: np.ndarray, correct: np.ndarray) -> float:
    """Area under the risk-coverage curve. Lower is better.

    Summarizes how well confidence ranks correctness: a perfect ranker puts all
    its errors at the far right of the curve, keeping the area small.
    """
    curve = risk_coverage_curve(scores, correct)
    if not curve:
        return 0.0
    return round(float(np.mean([point["risk"] for point in curve])), 6)


def calibration_report(
    scores: np.ndarray,
    correct: np.ndarray,
    calibrator: Calibrator | None = None,
    *,
    bins: int = DEFAULT_ECE_BINS,
) -> dict[str, Any]:
    """Everything M7 must report, before and after calibration."""
    scores = np.asarray(scores, dtype=float)
    correct = np.asarray(correct, dtype=float)
    report: dict[str, Any] = {
        "n": int(scores.size),
        "accuracy": round(float(correct.mean()), 6) if scores.size else 0.0,
        "mean_confidence": round(float(scores.mean()), 6) if scores.size else 0.0,
        "ece": expected_calibration_error(scores, correct, bins=bins),
        "aurc": aurc(scores, correct),
        "reliability": reliability_diagram(scores, correct, bins=bins),
    }
    if calibrator is not None:
        calibrated = calibrator.transform(scores)
        report["calibrated"] = {
            "method": calibrator.name,
            "ece": expected_calibration_error(calibrated, correct, bins=bins),
            # AURC is rank-based, so a monotone calibrator leaves it unchanged.
            # Reported anyway: a change here means the map was not monotone.
            "aurc": aurc(calibrated, correct),
            "mean_confidence": round(float(calibrated.mean()), 6) if scores.size else 0.0,
            "reliability": reliability_diagram(calibrated, correct, bins=bins),
        }
    return report


__all__ = [
    "DEFAULT_ECE_BINS",
    "Calibrator",
    "IsotonicCalibrator",
    "TemperatureScaler",
    "aurc",
    "calibration_report",
    "expected_calibration_error",
    "fit_isotonic",
    "fit_temperature",
    "reliability_diagram",
    "risk_coverage_curve",
]
