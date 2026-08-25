"""Tests for exact kNN blocking.

The finiteness guard is the point of this module's tests. A NaN in the
embedding matrix does not raise and does not produce a wrong number: every
comparison against NaN is False, so the affected claim simply collects no
neighbours, never merges, and becomes a singleton. The graph still builds and
the counts still look plausible.

The usual signal for this -- NumPy's `invalid value encountered in matmul` --
is unavailable on macOS/ARM, where Accelerate raises that warning together with
`divide by zero` and `overflow` on every call regardless of the data. See the
module docstring in `veritas/canonicalize/blocking.py`.
"""

import numpy as np
import pytest

from veritas.canonicalize.blocking import knn


def _unit_rows(n: int, dim: int = 8, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.normal(size=(n, dim)).astype("float32")
    return v / np.linalg.norm(v, axis=1, keepdims=True)


class TestNonFiniteInputIsRejected:
    """A NaN must fail loudly here, because downstream it fails silently."""

    def test_nan_raises(self):
        v = _unit_rows(10)
        v[3, 0] = np.nan
        with pytest.raises(ValueError, match="NaN or inf"):
            knn(v, 5)

    def test_inf_raises(self):
        v = _unit_rows(10)
        v[7, 2] = np.inf
        with pytest.raises(ValueError, match="NaN or inf"):
            knn(v, 5)

    def test_clean_input_is_accepted_and_produces_no_nan(self):
        sims, idx = knn(_unit_rows(50), 10)
        assert not np.isnan(sims).any()
        assert sims.shape == (50, 10)
        assert idx.shape == (50, 10)


class TestNeighbourSelection:
    def test_a_claim_is_never_its_own_neighbour(self):
        _, idx = knn(_unit_rows(40), 10)
        for row in range(40):
            assert row not in idx[row], f"row {row} matched itself"

    def test_similarities_are_sorted_descending(self):
        sims, _ = knn(_unit_rows(40), 10)
        assert np.all(np.diff(sims, axis=1) <= 1e-6)

    def test_identical_rows_are_mutual_nearest_neighbours(self):
        v = _unit_rows(20)
        v[5] = v[11]
        sims, idx = knn(v, 3)
        assert idx[5][0] == 11
        assert idx[11][0] == 5
        assert sims[5][0] == pytest.approx(1.0, abs=1e-5)

    def test_k_is_clamped_to_available_neighbours(self):
        sims, idx = knn(_unit_rows(4), 25)
        assert sims.shape == (4, 3)
        assert idx.shape == (4, 3)

    def test_results_are_identical_across_block_boundaries(self):
        """Row blocking must not change the answer."""
        v = _unit_rows(300)
        a_sims, a_idx = knn(v, 5, block_size=512)
        b_sims, b_idx = knn(v, 5, block_size=64)
        assert np.array_equal(a_idx, b_idx)
        assert np.allclose(a_sims, b_sims)
