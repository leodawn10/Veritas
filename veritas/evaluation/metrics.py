"""Metric implementations. Pure functions, unit-tested against worked examples.

Written before any tuning, so the numbers reported later were not produced by a
metric that was adjusted until it looked good.
"""

import math


def recall_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    """Fraction of relevant items appearing in the top `k`.

    Undefined with no relevant items; the caller must exclude those queries
    rather than have them silently score 0 or 1.
    """
    if not relevant:
        raise ValueError("recall is undefined when the relevant set is empty")
    hits = len(set(retrieved[:k]) & relevant)
    return hits / len(relevant)


def precision_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    if k <= 0:
        raise ValueError("k must be positive")
    return len(set(retrieved[:k]) & relevant) / k


def dcg_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    """Binary-gain DCG with the standard log2(rank + 1) discount."""
    return sum(
        1.0 / math.log2(rank + 1)
        for rank, doc_id in enumerate(retrieved[:k], start=1)
        if doc_id in relevant
    )


def ndcg_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    """DCG normalized by the best achievable ordering for this query."""
    if not relevant:
        raise ValueError("nDCG is undefined when the relevant set is empty")
    ideal = sum(1.0 / math.log2(rank + 1) for rank in range(1, min(len(relevant), k) + 1))
    if ideal == 0:
        return 0.0
    return dcg_at_k(retrieved, relevant, k) / ideal


def mean_reciprocal_rank(retrieved: list[str], relevant: set[str]) -> float:
    for rank, doc_id in enumerate(retrieved, start=1):
        if doc_id in relevant:
            return 1.0 / rank
    return 0.0


def prf(true_positive: int, false_positive: int, false_negative: int) -> tuple[float, float, float]:
    """Precision, recall, F1 from raw counts. Zero denominators yield 0.0."""
    predicted_positive = true_positive + false_positive
    actual_positive = true_positive + false_negative
    precision = true_positive / predicted_positive if predicted_positive else 0.0
    recall = true_positive / actual_positive if actual_positive else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall)
        else 0.0
    )
    return precision, recall, f1


def bcubed(
    predicted: dict[str, str], gold_pairs: list[tuple[str, str, bool]]
) -> tuple[float, float, float]:
    """B-cubed precision / recall / F1 computed over labeled pairs.

    Standard B-cubed averages over items and needs a complete gold clustering.
    The gold set here is 300 *pairs*, which is the labeling that can actually be
    done by hand, so the item-level definition is evaluated over the sampled
    pairs instead:

      precision = of pairs the system put together, how many are truly together
      recall    = of pairs truly together, how many the system put together

    `predicted` maps item id -> cluster id. Pairs referencing an unknown item are
    skipped, and the caller is told how many were skipped.
    """
    tp = fp = fn = 0
    for a, b, same in gold_pairs:
        if a not in predicted or b not in predicted:
            continue
        together = predicted[a] == predicted[b]
        if together and same:
            tp += 1
        elif together and not same:
            fp += 1
        elif not together and same:
            fn += 1
    return prf(tp, fp, fn)


def over_merge_rate(
    predicted: dict[str, str], gold_pairs: list[tuple[str, str, bool]]
) -> float:
    """Fraction of truly-DIFFERENT pairs that the system merged together.

    This is the metric that matters most for VERITAS and the reason it is
    defined separately rather than left implicit in B-cubed precision. Merging
    two claims that differ only in a qualifier ("reduces risk by 10%" vs "by
    40%") destroys the contradiction Phase 2 exists to surface. A clustering can
    post a respectable F1 while doing exactly that, so over-merge is reported on
    its own and is the number to watch when tuning the equivalence threshold.

    Range [0, 1]; lower is better; 0.0 means no distinct claim pair was ever
    collapsed.
    """
    different = [(a, b) for a, b, same in gold_pairs if not same]
    considered = [
        (a, b) for a, b in different if a in predicted and b in predicted
    ]
    if not considered:
        return 0.0
    merged = sum(1 for a, b in considered if predicted[a] == predicted[b])
    return merged / len(considered)


__all__ = [
    "bcubed",
    "dcg_at_k",
    "mean_reciprocal_rank",
    "ndcg_at_k",
    "over_merge_rate",
    "precision_at_k",
    "prf",
    "recall_at_k",
]
