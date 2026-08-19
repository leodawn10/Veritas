"""The contested-domain query plan.

Nutrition science was chosen because its disagreements are real, public, and
*quantitative* — two meta-analyses of the same question routinely report
different effect sizes for different populations, which is exactly the shape of
conflict Phase 2 must distinguish from a scope mismatch.

Each topic below is a live controversy, not a settled question:

  saturated_fat      PURE/Siri-Tarino vs the AHA advisory — does replacing SFA
                     with PUFA reduce CVD events?
  vitamin_d          VITAL and D-Health largely null vs earlier positive
                     fracture/mortality meta-analyses.
  sodium             The J-curve: is very low sodium intake harmful?
  red_meat           The 2019 NutriRECS guidelines vs essentially every other
                     dietary body.
  low_carb           Low-carb vs low-fat for weight loss and metabolic markers.
  intermittent_fast  TRE/ADF vs simple caloric restriction — any independent effect?
  omega3             REDUCE-IT vs STRENGTH vs VITAL on cardiovascular outcomes.
  sweeteners         Non-nutritive sweeteners: weight-neutral, helpful, or harmful?
  eggs_cholesterol   Dietary cholesterol and CVD risk.
  coffee             Coffee and mortality/arrhythmia risk.

The `TIER_QUERIES` mapping is what produces credibility variance: the same topic
is queried once per publication tier.
"""

from typing import Final

TOPICS: Final[dict[str, str]] = {
    "saturated_fat": '("saturated fat" OR "saturated fatty acids") AND (cardiovascular OR "coronary heart disease" OR mortality)',
    "vitamin_d": '("vitamin D" OR cholecalciferol) AND (fracture OR "bone mineral density" OR mortality OR supplementation)',
    "sodium": '("dietary sodium" OR "salt intake" OR "sodium reduction") AND ("blood pressure" OR cardiovascular OR mortality)',
    "red_meat": '("red meat" OR "processed meat") AND (cancer OR cardiovascular OR mortality)',
    "low_carb": '("low carbohydrate diet" OR "ketogenic diet") AND ("weight loss" OR "low fat diet" OR "glycemic control")',
    "intermittent_fasting": '("intermittent fasting" OR "time restricted eating" OR "alternate day fasting") AND ("weight loss" OR "caloric restriction" OR metabolic)',
    "omega3": '("omega-3" OR "fish oil" OR "eicosapentaenoic acid") AND (cardiovascular OR triglycerides OR mortality)',
    "sweeteners": '("artificial sweeteners" OR "non-nutritive sweeteners" OR aspartame OR sucralose) AND (weight OR "glucose tolerance" OR cardiometabolic)',
    "eggs_cholesterol": '("dietary cholesterol" OR "egg consumption") AND (cardiovascular OR "serum cholesterol" OR mortality)',
    "coffee": '(coffee OR caffeine) AND (mortality OR arrhythmia OR "cardiovascular disease")',
}

# tier -> (Europe PMC filter fragment, how many results to REQUEST, how many to KEEP)
#
# Request and keep are separate numbers. The low-rigor tiers must be
# over-requested because most of their results have no abstract, but they must
# still be quota-capped on the way in, or a topic whose editorials happen to be
# abstract-rich would dominate the corpus.
# Filters are additive to the topic query. The mix is deliberately weighted
# toward peer-reviewed work with a substantial minority of weaker sources, which
# is roughly what a real research corpus looks like.
# The low-rigor tiers are over-requested on purpose. MEDLINE indexes news items,
# editorials, and letters largely as citations: measured over 100 results per
# type, only 12-24% carry an abstract of usable length, versus 100% for
# preprints. Requesting 6 of them yields roughly one document. Requesting 100
# yields the ~20 that actually have text, which is what buys the credibility
# variance Phase 2 needs.
TIER_QUERIES: Final[dict[str, tuple[str, int, int]]] = {
    "peer_reviewed_trial": ('AND (PUB_TYPE:"Randomized Controlled Trial")', 8, 8),
    "peer_reviewed_review": ('AND (PUB_TYPE:"review" OR PUB_TYPE:"Meta-Analysis")', 10, 10),
    "preprint": ('AND (SRC:"PPR")', 6, 6),
    "news": ('AND (PUB_TYPE:"news")', 100, 6),
    "editorial": ('AND (PUB_TYPE:"editorial")', 60, 4),
    "letter": ('AND (PUB_TYPE:"letter")', 60, 4),
    "comment": ('AND (PUB_TYPE:"comment")', 60, 4),
}

# How each tier maps onto the contract's closed `source_type` vocabulary.
TIER_TO_SOURCE_TYPE: Final[dict[str, str]] = {
    "peer_reviewed_trial": "peer_reviewed",
    "peer_reviewed_review": "peer_reviewed",
    "preprint": "preprint",
    "news": "news",
    "editorial": "other",
    "letter": "other",
    "comment": "other",
}


def build_queries() -> list[tuple[str, str, str, int, int]]:
    """Return (topic, tier, full_query, request_size, keep_quota) for the plan."""
    plan: list[tuple[str, str, str, int, int]] = []
    for topic, base in TOPICS.items():
        for tier, (filt, request, keep) in TIER_QUERIES.items():
            plan.append((topic, tier, f"({base}) {filt}", request, keep))
    return plan


__all__ = ["TIER_QUERIES", "TIER_TO_SOURCE_TYPE", "TOPICS", "build_queries"]
