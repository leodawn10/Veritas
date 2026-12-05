"""Adversarial tests for claim equivalence.

These are the cases that decide whether VERITAS works at all. If a clusterer
merges two claims that differ only in a qualifier, the contradiction between
them stops existing — not as a wrong answer Phase 2 could correct, but as an
*absent* one it can never see. Every test here is a merge that must be refused.
"""

import pytest

from veritas.canonicalize.equivalence import decide, qualifiers_conflict
from veritas.contracts import EvidenceSpan, RawClaim

pytestmark = pytest.mark.contract

DOC = "doc_adv"


def claim(
    text: str,
    *,
    qualifiers: dict | None = None,
    polarity: str = "affirm",
    claim_type: str = "quantitative",
    claim_id: str = "rc_x",
) -> RawClaim:
    return RawClaim(
        raw_claim_id=claim_id,
        doc_id=DOC,
        source_id="src_x",
        text=text,
        evidence=[EvidenceSpan(doc_id=DOC, start_char=0, end_char=len(text), text=text)],
        claim_type=claim_type,
        polarity=polarity,
        qualifiers=qualifiers or {},
        extraction_confidence=0.9,
    )


class TestNumericDisagreementMustNotMerge:
    """The canonical failure: same sentence shape, different magnitude."""

    def test_ten_percent_and_forty_percent_are_different_claims(self):
        a = claim("Vitamin D reduces fracture risk by 10%.", qualifiers={"effect_size": "10%"})
        b = claim("Vitamin D reduces fracture risk by 40%.", qualifiers={"effect_size": "40%"})
        # Similarity is deliberately set to 0.99: these sentences ARE nearly
        # identical to an embedding model. Only the qualifier gate saves us.
        decision = decide(a, b, similarity=0.99, threshold=0.85)
        assert not decision.equivalent
        assert decision.reason == "qualifier_conflict:effect_size"

    def test_differing_hazard_ratios_are_different_claims(self):
        a = claim("Statins reduce mortality.", qualifiers={"effect_size": "HR 0.87"})
        b = claim("Statins reduce mortality.", qualifiers={"effect_size": "HR 0.62"})
        assert not decide(a, b, 0.999, threshold=0.85).equivalent

    def test_identical_effect_sizes_do_not_block(self):
        a = claim("Vitamin D reduces fracture risk by 10%.", qualifiers={"effect_size": "10%"})
        b = claim("Vitamin D lowers fracture risk by 10%.", qualifiers={"effect_size": "10%"})
        assert decide(a, b, 0.95, threshold=0.85).equivalent


class TestScopeMismatchMustNotMerge:
    def test_adults_and_children_are_different_claims(self):
        a = claim("Sodium reduction lowers blood pressure.", qualifiers={"population": "adults"})
        b = claim("Sodium reduction lowers blood pressure.", qualifiers={"population": "children"})
        decision = decide(a, b, 0.99, threshold=0.85)
        assert not decision.equivalent
        assert decision.reason == "qualifier_conflict:population"

    def test_different_doses_are_different_claims(self):
        a = claim("Vitamin D raises serum 25(OH)D.", qualifiers={"dose": "800 IU/day"})
        b = claim("Vitamin D raises serum 25(OH)D.", qualifiers={"dose": "4000 IU/day"})
        assert not decide(a, b, 0.99, threshold=0.85).equivalent

    def test_different_timeframes_are_different_claims(self):
        a = claim("TRE reduces fat mass.", qualifiers={"timeframe": "8 weeks"})
        b = claim("TRE reduces fat mass.", qualifiers={"timeframe": "52 weeks"})
        assert not decide(a, b, 0.99, threshold=0.85).equivalent

    def test_broader_and_narrower_population_may_merge(self):
        # "adults" vs "adults over 65" is a granularity difference, not a
        # disagreement. Over-splitting on it would fragment every cluster.
        a = claim("Vitamin D reduces fractures.", qualifiers={"population": "adults"})
        b = claim("Vitamin D reduces fractures.", qualifiers={"population": "adults over 65"})
        assert decide(a, b, 0.95, threshold=0.85).equivalent


class TestPolarityMustNotMerge:
    def test_a_claim_and_its_negation_never_merge(self):
        # The single most dangerous merge: a finding and its null result are
        # nearly identical strings.
        a = claim("Omega-3 supplementation reduces cardiovascular events.", polarity="affirm")
        b = claim(
            "Omega-3 supplementation does not reduce cardiovascular events.",
            polarity="negate",
        )
        decision = decide(a, b, 0.98, threshold=0.85)
        assert not decision.equivalent
        assert decision.reason == "polarity_differs"


class TestOmittedQualifiersAreNotConflicts:
    def test_missing_on_one_side_does_not_block(self):
        # Abstracts routinely omit an obvious population. Treating an omission
        # as disagreement would over-split severely.
        a = claim("Coffee lowers mortality.", qualifiers={"population": "adults"})
        b = claim("Coffee lowers mortality.", qualifiers={})
        assert qualifiers_conflict(a.qualifiers, b.qualifiers) is None
        assert decide(a, b, 0.95, threshold=0.85).equivalent

    def test_comparator_difference_does_not_block(self):
        # "placebo" vs "control" is phrasing, not disagreement, so comparator is
        # deliberately excluded from the conflicting set.
        a = claim("KD reduces weight.", qualifiers={"comparator": "placebo"})
        b = claim("KD reduces weight.", qualifiers={"comparator": "control diet"})
        assert qualifiers_conflict(a.qualifiers, b.qualifiers) is None


class TestSimilarityIsNeverSufficientAlone:
    def test_high_similarity_cannot_override_a_qualifier_conflict(self):
        a = claim("X reduces Y by 5%.", qualifiers={"effect_size": "5%"})
        b = claim("X reduces Y by 50%.", qualifiers={"effect_size": "50%"})
        for similarity in (0.90, 0.95, 0.99, 1.0):
            assert not decide(a, b, similarity, threshold=0.85).equivalent

    def test_low_similarity_blocks_even_with_no_conflicts(self):
        a = claim("Coffee lowers mortality.")
        b = claim("Sodium raises blood pressure.")
        decision = decide(a, b, 0.30, threshold=0.85)
        assert not decision.equivalent
        assert decision.reason == "below_similarity_threshold"

    def test_claim_type_difference_blocks(self):
        a = claim("X is associated with Y.", claim_type="correlational")
        b = claim("X causes Y.", claim_type="causal")
        assert not decide(a, b, 0.97, threshold=0.85).equivalent


class TestConfidenceIntervalIsNotAnEffectSize:
    """Regression test for a real defect the evaluation harness caught.

    The effect-size regex used to match the bare percentage in "95% CI", so two
    claims reporting SMD -0.26 and SMD -0.30 both recorded effect_size="95%".
    Identical values meant no conflict, and the two numerically different claims
    merged. Measured over-merge on high-similarity pairs was 0.78 before the fix.
    """

    def test_confidence_interval_label_is_not_captured_as_effect_size(self):
        from veritas.extraction.rule_extractor import _EFFECT_SIZE

        match = _EFFECT_SIZE.search("SMD (Hedges's g) -0.26, 95% CI -0.51, 0.00.")
        assert match is not None
        assert "95%" not in match.group(1), "captured the CI label instead of the estimate"
        assert "0.26" in match.group(1)

    def test_two_different_smds_now_conflict(self):
        from veritas.extraction.rule_extractor import _extract_qualifiers

        qa = _extract_qualifiers("SMD (Hedges's g) -0.26, 95% CI -0.51, 0.00.")
        qb = _extract_qualifiers("SMD (Hedges's g) -0.30, 95% CI -0.55, -0.05.")
        assert qualifiers_conflict(qa, qb) == "effect_size"


class TestConcentrationIsNotADose:
    """Regression test: `mg/dL` is a concentration, not a dose.

    The dose regex had no boundary after its unit, so "HDL (MD = 1.97 mg/dL)"
    captured "1.97 mg/d" -- an effect size recorded as a dose on a claim about
    time-restricted eating, an intervention with no dose at all. A phantom dose
    is not inert: the equivalence gate blocks merges on dose conflict, and
    Phase 2's typology reads a dose difference as scope_mismatch, the one rule
    that suppresses a finding rather than surfacing it.
    """

    def test_mg_per_dl_is_not_captured_as_a_dose(self):
        from veritas.extraction.rule_extractor import _extract_qualifiers

        q = _extract_qualifiers(
            "Compared with control interventions, TRE significantly improved "
            "HDL (MD = 1.97 mg/dL, 95% CI: 0.96 to 2.99)."
        )
        assert "dose" not in q, f"captured a dose from a concentration: {q.get('dose')!r}"

    def test_mmol_per_litre_is_not_captured_as_a_dose(self):
        from veritas.extraction.rule_extractor import _extract_qualifiers

        assert "dose" not in _extract_qualifiers("LDL fell by 0.4 mmol/L over 12 weeks.")

    def test_real_doses_still_parse(self):
        from veritas.extraction.rule_extractor import _extract_qualifiers

        for text, expected in [
            ("Supplementation with 2000 IU/day of vitamin D reduced deficiency.", "2000 IU/day"),
            ("3 g/day EPA and DHA lowered triglycerides in adults.", "3 g/day"),
            ("Sodium intake below 2300 mg/day was associated with lower risk.", "2300 mg/day"),
            ("A daily dose of 250 mcg selenium was well tolerated.", "250 mcg"),
            # Found by scanning the corpus: the first version of this guard
            # rejected stacked per-units, losing a genuine dose.
            ("Rats were treated with oral high-dose EPA (600 mg/kg/day) daily.", "600 mg/kg/day"),
        ]:
            assert _extract_qualifiers(text).get("dose") == expected

    def test_areal_density_is_not_a_dose(self):
        """`g/cm2` is a bone-density unit; it appeared as a phantom dose in the corpus."""
        from veritas.extraction.rule_extractor import _extract_qualifiers

        assert "dose" not in _extract_qualifiers(
            "Mean BMD was 0.931 plus or minus 0.10 g/cm2 at the lumbar spine in adults."
        )

    def test_long_unit_forms_survive_the_prefix_guard(self):
        """`grams?` must precede `g` in the alternation, or "5 grams" stops matching."""
        from veritas.extraction.rule_extractor import _extract_qualifiers

        assert _extract_qualifiers("Participants ate 5 grams of fibre daily.")["dose"] == "5 grams"
