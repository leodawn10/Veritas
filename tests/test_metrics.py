"""Metric unit tests against hand-computed worked examples.

Written so the reported numbers are backed by metrics that were themselves
verified, rather than by code that merely ran without crashing.
"""

import math

import pytest

from veritas.evaluation.metrics import (
    bcubed,
    dcg_at_k,
    mean_reciprocal_rank,
    ndcg_at_k,
    over_merge_rate,
    precision_at_k,
    prf,
    recall_at_k,
)

pytestmark = pytest.mark.contract


class TestRecall:
    def test_all_relevant_retrieved(self):
        assert recall_at_k(["a", "b", "c"], {"a", "b"}, 3) == 1.0

    def test_half_retrieved(self):
        assert recall_at_k(["a", "x"], {"a", "b"}, 2) == 0.5

    def test_cutoff_is_respected(self):
        assert recall_at_k(["x", "y", "a"], {"a"}, 2) == 0.0

    def test_empty_relevant_set_raises(self):
        # Scoring a query with no relevant documents as either 0 or 1 would
        # quietly bias the average; the caller must exclude it.
        with pytest.raises(ValueError):
            recall_at_k(["a"], set(), 10)


class TestPrecisionAndDcg:
    def test_precision_at_k(self):
        assert precision_at_k(["a", "x", "b", "y"], {"a", "b"}, 4) == 0.5

    def test_dcg_worked_example(self):
        # Relevant at ranks 1 and 3: 1/log2(2) + 1/log2(4) = 1.0 + 0.5
        assert dcg_at_k(["a", "x", "b"], {"a", "b"}, 3) == pytest.approx(1.5)

    def test_ndcg_perfect_ordering_is_one(self):
        assert ndcg_at_k(["a", "b", "x"], {"a", "b"}, 3) == pytest.approx(1.0)

    def test_ndcg_penalizes_bad_ordering(self):
        good = ndcg_at_k(["a", "x", "y"], {"a"}, 3)
        bad = ndcg_at_k(["x", "y", "a"], {"a"}, 3)
        assert good == 1.0
        assert bad == pytest.approx(1 / math.log2(4))
        assert bad < good

    def test_mrr(self):
        assert mean_reciprocal_rank(["x", "a"], {"a"}) == 0.5
        assert mean_reciprocal_rank(["x", "y"], {"a"}) == 0.0


class TestPrf:
    def test_worked_example(self):
        precision, recall, f1 = prf(true_positive=8, false_positive=2, false_negative=4)
        assert precision == pytest.approx(0.8)
        assert recall == pytest.approx(2 / 3)
        assert f1 == pytest.approx(2 * 0.8 * (2 / 3) / (0.8 + 2 / 3))

    def test_zero_denominators_do_not_explode(self):
        assert prf(0, 0, 0) == (0.0, 0.0, 0.0)


class TestBcubed:
    def test_perfect_clustering(self):
        predicted = {"a": "n1", "b": "n1", "c": "n2"}
        gold = [("a", "b", True), ("a", "c", False)]
        precision, recall, f1 = bcubed(predicted, gold)
        assert (precision, recall, f1) == (1.0, 1.0, 1.0)

    def test_over_merged_clustering_loses_precision(self):
        predicted = {"a": "n1", "b": "n1", "c": "n1"}  # everything in one node
        gold = [("a", "b", True), ("a", "c", False)]
        precision, recall, _ = bcubed(predicted, gold)
        assert precision == 0.5
        assert recall == 1.0

    def test_over_split_clustering_loses_recall(self):
        predicted = {"a": "n1", "b": "n2", "c": "n3"}  # nothing merged
        gold = [("a", "b", True), ("a", "c", False)]
        _, recall, _ = bcubed(predicted, gold)
        assert recall == 0.0

    def test_pairs_with_unknown_items_are_skipped(self):
        predicted = {"a": "n1", "b": "n1"}
        gold = [("a", "b", True), ("a", "missing", True)]
        _, recall, _ = bcubed(predicted, gold)
        assert recall == 1.0


class TestOverMergeRate:
    def test_no_over_merge(self):
        predicted = {"a": "n1", "b": "n2"}
        assert over_merge_rate(predicted, [("a", "b", False)]) == 0.0

    def test_total_over_merge(self):
        predicted = {"a": "n1", "b": "n1"}
        assert over_merge_rate(predicted, [("a", "b", False)]) == 1.0

    def test_same_pairs_are_ignored(self):
        # The metric is about collapsing DISTINCT claims; correctly merging
        # identical ones must not count against it.
        predicted = {"a": "n1", "b": "n1"}
        assert over_merge_rate(predicted, [("a", "b", True)]) == 0.0

    def test_half_over_merged(self):
        predicted = {"a": "n1", "b": "n1", "c": "n2", "d": "n3"}
        gold = [("a", "b", False), ("c", "d", False)]
        assert over_merge_rate(predicted, gold) == 0.5
