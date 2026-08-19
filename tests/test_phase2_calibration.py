"""Calibration and abstention tests.

Calibration is easy to write and easy to get subtly wrong, so these tests pin the
properties that make it meaningful: a monotone map must not reorder predictions,
ECE must actually fall on overconfident input, and the abstention threshold must
be selected from data rather than asserted.
"""

import numpy as np
import pytest

from veritas.phase2.abstention import (
    CONFIDENCE_WEIGHTS,
    AbstentionDecision,
    compute_signals,
    should_abstain,
    tune_threshold,
)
from veritas.phase2.calibration import (
    IsotonicCalibrator,
    TemperatureScaler,
    aurc,
    calibration_report,
    expected_calibration_error,
    fit_isotonic,
    fit_temperature,
    reliability_diagram,
    risk_coverage_curve,
)
from veritas.phase2.synthesis import ContradictionBrief, Position
from veritas.phase2.verification import SentenceVerdict, VerificationReport

pytestmark = pytest.mark.phase2


def overconfident(n=600, seed=0):
    """Scores clustered high while true accuracy is ~0.6 — the classic failure."""
    rng = np.random.default_rng(seed)
    scores = rng.uniform(0.75, 0.99, n)
    correct = (rng.uniform(0, 1, n) < 0.6).astype(float)
    return scores, correct


def wellcalibrated(n=600, seed=1):
    rng = np.random.default_rng(seed)
    scores = rng.uniform(0.05, 0.95, n)
    correct = (rng.uniform(0, 1, n) < scores).astype(float)
    return scores, correct


class TestECE:
    def test_overconfidence_produces_a_large_error(self):
        scores, correct = overconfident()
        assert expected_calibration_error(scores, correct) > 0.2

    def test_well_calibrated_scores_produce_a_small_error(self):
        scores, correct = wellcalibrated()
        assert expected_calibration_error(scores, correct) < 0.08

    def test_perfect_calibration_is_zero(self):
        scores = np.array([1.0] * 50 + [0.0] * 50)
        correct = np.array([1.0] * 50 + [0.0] * 50)
        assert expected_calibration_error(scores, correct) == pytest.approx(0.0, abs=1e-6)

    def test_empty_input_is_zero_not_a_crash(self):
        assert expected_calibration_error(np.array([]), np.array([])) == 0.0

    def test_lowest_bin_includes_its_left_edge(self):
        """A score of exactly 0.0 must land in a bin, not vanish."""
        rows = reliability_diagram(np.array([0.0, 0.5]), np.array([0.0, 1.0]), bins=10)
        assert sum(r["count"] for r in rows) == 2


class TestTemperatureScaling:
    def test_it_softens_overconfident_scores(self):
        scores, correct = overconfident()
        scaler = fit_temperature(scores, correct)
        assert scaler.temperature > 1.0, "overconfidence needs T > 1"
        assert scaler.transform(scores).mean() < scores.mean()

    def test_it_reduces_ece(self):
        scores, correct = overconfident()
        scaler = fit_temperature(scores, correct)
        before = expected_calibration_error(scores, correct)
        after = expected_calibration_error(scaler.transform(scores), correct)
        assert after < before

    def test_it_preserves_ranking_so_accuracy_is_unchanged(self):
        """The whole appeal of temperature scaling: calibration without cost."""
        scores, correct = overconfident()
        calibrated = fit_temperature(scores, correct).transform(scores)
        assert np.array_equal(np.argsort(scores), np.argsort(calibrated))

    def test_aurc_is_unchanged_by_a_monotone_map(self):
        scores, correct = overconfident()
        calibrated = fit_temperature(scores, correct).transform(scores)
        assert aurc(scores, correct) == pytest.approx(aurc(calibrated, correct), abs=1e-6)

    def test_identity_temperature_is_a_no_op(self):
        scores = np.array([0.2, 0.5, 0.8])
        assert TemperatureScaler(1.0).transform(scores) == pytest.approx(scores, abs=1e-5)

    def test_empty_fit_returns_identity(self):
        assert fit_temperature(np.array([]), np.array([])).temperature == 1.0


class TestIsotonic:
    def test_it_is_monotone_non_decreasing(self):
        scores, correct = overconfident()
        calibrator = fit_isotonic(scores, correct)
        grid = np.linspace(0.01, 0.99, 100)
        mapped = calibrator.transform(grid)
        assert np.all(np.diff(mapped) >= -1e-9)

    def test_it_reduces_ece_on_its_own_fitting_data(self):
        scores, correct = overconfident()
        calibrator = fit_isotonic(scores, correct)
        before = expected_calibration_error(scores, correct)
        after = expected_calibration_error(calibrator.transform(scores), correct)
        assert after < before

    def test_it_recovers_a_known_distortion(self):
        raw = np.linspace(0.01, 0.99, 400)
        correct = (raw**2 > np.linspace(0, 1, 400)).astype(float)
        calibrator = fit_isotonic(raw, correct)
        assert expected_calibration_error(calibrator.transform(raw), correct) < 0.1

    def test_empty_fit_is_the_identity(self):
        calibrator = fit_isotonic(np.array([]), np.array([]))
        probe = np.array([0.3, 0.7])
        assert calibrator.transform(probe) == pytest.approx(probe)

    def test_duplicate_scores_do_not_break_interpolation(self):
        scores = np.array([0.5] * 10 + [0.9] * 10)
        correct = np.array([0.0] * 10 + [1.0] * 10)
        calibrator = fit_isotonic(scores, correct)
        assert np.all(np.isfinite(calibrator.transform(np.array([0.5, 0.7, 0.9]))))


class TestRiskCoverage:
    def test_risk_rises_as_coverage_grows_when_confidence_ranks_well(self):
        scores = np.linspace(0.99, 0.01, 100)
        correct = (scores > 0.5).astype(float)
        curve = risk_coverage_curve(scores, correct)
        assert curve[0]["risk"] == 0.0
        assert curve[-1]["risk"] == pytest.approx(0.5, abs=0.01)
        assert curve[-1]["coverage"] == 1.0

    def test_a_useless_score_has_flat_risk(self):
        rng = np.random.default_rng(3)
        scores = rng.uniform(0, 1, 400)
        correct = (rng.uniform(0, 1, 400) < 0.5).astype(float)
        curve = risk_coverage_curve(scores, correct)
        assert curve[-1]["risk"] == pytest.approx(0.5, abs=0.06)

    def test_aurc_is_lower_for_a_better_ranker(self):
        good_scores = np.linspace(0.99, 0.01, 200)
        labels = (good_scores > 0.5).astype(float)
        rng = np.random.default_rng(5)
        shuffled = rng.permutation(good_scores)
        assert aurc(good_scores, labels) < aurc(shuffled, labels)

    def test_empty_curve_is_empty(self):
        assert risk_coverage_curve(np.array([]), np.array([])) == []
        assert aurc(np.array([]), np.array([])) == 0.0


class TestCalibrationReport:
    def test_report_carries_before_and_after(self):
        scores, correct = overconfident()
        scaler = fit_temperature(scores, correct)
        report = calibration_report(scores, correct, scaler)
        assert report["n"] == scores.size
        assert report["calibrated"]["method"] == "temperature"
        assert report["calibrated"]["ece"] < report["ece"]
        assert len(report["reliability"]) == 10

    def test_report_without_a_calibrator_omits_the_after_block(self):
        scores, correct = wellcalibrated()
        assert "calibrated" not in calibration_report(scores, correct)


class TestConfidenceSignals:
    def _report(self, statuses):
        return VerificationReport(
            tuple(SentenceVerdict(f"s{i}", s, "r") for i, s in enumerate(statuses))
        )

    def _brief(self, downgraded=False):
        left = Position("n1", "A.", ("s1",), 0.5)
        right = Position("n2", "B.", ("s2",), 0.5)
        return ContradictionBrief(left, right, "direct_negation", "r", downgraded=downgraded)

    def test_weights_sum_to_one(self):
        assert sum(CONFIDENCE_WEIGHTS.values()) == pytest.approx(1.0)

    def test_full_support_and_evidence_is_high_confidence(self):
        signals = compute_signals(self._report(["supported"] * 3), [], 4)
        assert signals.confidence == pytest.approx(1.0)

    def test_unsupported_sentences_drive_confidence_down(self):
        good = compute_signals(self._report(["supported"] * 4), [], 4)
        bad = compute_signals(self._report(["unsupported"] * 4), [], 4)
        assert bad.confidence < good.confidence
        assert bad.support == 0.0

    def test_thin_evidence_lowers_confidence(self):
        thin = compute_signals(self._report(["supported"]), [], 1)
        thick = compute_signals(self._report(["supported"]), [], 4)
        assert thin.confidence < thick.confidence

    def test_unresolved_conflict_lowers_confidence(self):
        clean = compute_signals(self._report(["supported"]), [], 4)
        conflicted = compute_signals(self._report(["supported"]), [self._brief()], 4)
        assert conflicted.confidence < clean.confidence

    def test_a_scope_mismatch_does_not_lower_confidence(self):
        """Compatible findings about different things are not a dispute."""
        clean = compute_signals(self._report(["supported"]), [], 4)
        downgraded = compute_signals(
            self._report(["supported"]), [self._brief(downgraded=True)], 4
        )
        assert downgraded.confidence == pytest.approx(clean.confidence)

    def test_no_checked_sentences_yields_zero_support(self):
        assert compute_signals(self._report(["unchecked"]), [], 4).support == 0.0


class TestThresholdTuning:
    def test_threshold_is_selected_from_data(self):
        scores = np.linspace(0.99, 0.01, 200)
        correct = (scores > 0.5).astype(float)
        tuned = tune_threshold(scores, correct, target_risk=0.05)
        assert tuned["target_met"] is True
        assert tuned["achieved_risk"] <= 0.05
        assert tuned["coverage"] > 0.4, "it should keep as much coverage as the target allows"

    def test_unreachable_target_is_reported_not_faked(self):
        rng = np.random.default_rng(7)
        scores = rng.uniform(0, 1, 200)
        correct = np.zeros(200)  # everything is wrong
        tuned = tune_threshold(scores, correct, target_risk=0.01)
        assert tuned["target_met"] is False

    def test_stricter_targets_do_not_increase_coverage(self):
        scores = np.linspace(0.99, 0.01, 300)
        correct = (scores > 0.4).astype(float)
        strict = tune_threshold(scores, correct, target_risk=0.02)
        loose = tune_threshold(scores, correct, target_risk=0.30)
        assert strict["coverage"] <= loose["coverage"]

    def test_empty_input_abstains_from_everything(self):
        tuned = tune_threshold(np.array([]), np.array([]))
        assert tuned["coverage"] == 0.0
        assert tuned["target_met"] is False


class TestAbstentionDecision:
    def _report(self, statuses):
        return VerificationReport(
            tuple(SentenceVerdict(f"s{i}", s, "r") for i, s in enumerate(statuses))
        )

    def test_strong_evidence_answers(self):
        decision = should_abstain(self._report(["supported"] * 3), [], 4, threshold=0.5)
        assert decision.abstain is False
        assert "meets" in decision.reason

    def test_weak_support_abstains(self):
        decision = should_abstain(self._report(["unsupported"] * 3), [], 1, threshold=0.5)
        assert decision.abstain is True

    def test_the_reason_names_the_weakest_signal(self):
        decision = should_abstain(self._report(["unsupported"] * 3), [], 4, threshold=0.9)
        assert "verifier support" in decision.reason

    def test_calibration_changes_the_decision(self):
        """If calibration cannot flip a borderline call, it is not doing anything."""
        report = self._report(["supported", "supported", "unsupported"])
        raw = should_abstain(report, [], 4, threshold=0.80)
        # A scaler that softens confidence should push this below the threshold.
        softened = should_abstain(report, [], 4, threshold=0.80, calibrator=TemperatureScaler(3.0))
        assert softened.calibrated_confidence < raw.calibrated_confidence
        assert softened.abstain is True

    def test_decision_is_fully_inspectable(self):
        decision = should_abstain(self._report(["supported"]), [], 4, threshold=0.5)
        payload = decision.as_dict()
        assert set(payload["signals"]) == {"support", "evidence", "agreement", "confidence"}
        assert isinstance(decision, AbstentionDecision)

    def test_isotonic_calibrator_is_accepted_too(self):
        calibrator = IsotonicCalibrator((0.0, 1.0), (0.0, 1.0))
        decision = should_abstain(self._report(["supported"]), [], 4, 0.5, calibrator)
        assert decision.calibrated_confidence == pytest.approx(1.0)
