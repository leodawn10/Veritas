"""Exact k-nearest-neighbour blocking over claim embeddings, in NumPy.

Why not FAISS here: on macOS/ARM, `faiss-cpu` and PyTorch each link their own
copy of `libomp`, and FAISS's OpenMP-parallel *batch* search aborts the process
(`OMP: Error #15`) once both are loaded. The documented escape hatch,
`KMP_DUPLICATE_LIB_OK=TRUE`, is described by the OpenMP runtime itself as unsafe
and capable of "silently producing incorrect results" — which is disqualifying
for a pipeline whose entire premise is verifiable, reproducible output.

At this scale FAISS buys nothing anyway. Blocking over a few thousand claims is
one dense matrix product: 2,000 x 768 against its transpose is ~4M dot products,
milliseconds in BLAS, and *exact* rather than approximate. FAISS remains in use
for the persisted chunk and node indexes, where only single-query searches and
index writes are performed.

On macOS/ARM the matrix product below emits three RuntimeWarnings on every call
— `divide by zero`, `overflow`, and `invalid value`, all reported against
`matmul`. They are Accelerate's, not this code's: NumPy links Apple's Accelerate
BLAS by default on Apple silicon, and its SIMD kernels set floating-point
exception flags on the padding lanes at a matrix edge, which NumPy then
surfaces. Verified over the same 1,877 persisted node vectors on macOS/ARM and
on Linux/OpenBLAS: input NaN 0, output NaN 0, and a similarity range identical
to seven decimal places (0.4771934, 0.9967516) on both.

They are deliberately not silenced with `np.errstate`. Suppressing them would
also hide a genuine NaN, and a NaN here is silent by construction: every
comparison against it is False, so the affected claim collects no neighbours,
never merges, and becomes a singleton without anything failing. Since the
warning channel is jammed on this platform, `knn` checks its input for
finiteness explicitly instead.

Vectors are assumed L2-normalized, so the inner product is cosine similarity.
"""

from typing import Any

import numpy as np


def knn(
    vectors: np.ndarray[Any, Any], k: int, *, block_size: int = 512
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """Exact top-`k` neighbours for every row. Returns (similarities, indices).

    Each row excludes itself. Results are sorted by descending similarity, with
    ties broken by ascending index so the output is deterministic.

    Processed in row blocks to bound peak memory: the full similarity matrix for
    n rows is n^2 floats, which is fine at 2,000 claims and is not at 200,000.
    """
    if vectors.ndim != 2:
        raise ValueError(f"expected 2-D vectors, got shape {vectors.shape}")
    if not np.isfinite(vectors).all():
        raise ValueError(
            "vectors contain NaN or inf; every comparison against NaN is False, so the "
            "affected claim would silently receive an empty neighbour list rather than fail"
        )
    n = vectors.shape[0]
    if n == 0:
        return np.zeros((0, 0), dtype="float32"), np.zeros((0, 0), dtype="int64")

    k = max(0, min(k, n - 1))
    if k == 0:
        return np.zeros((n, 0), dtype="float32"), np.zeros((n, 0), dtype="int64")

    sims_out = np.zeros((n, k), dtype="float32")
    idx_out = np.zeros((n, k), dtype="int64")

    for start in range(0, n, block_size):
        end = min(start + block_size, n)
        block = vectors[start:end] @ vectors.T  # (rows, n) cosine similarities

        # Remove self-matches before selecting, so a claim never blocks with itself.
        for row in range(end - start):
            block[row, start + row] = -np.inf

        # argpartition for the top-k, then an exact sort of just those k.
        top = np.argpartition(-block, kth=k - 1, axis=1)[:, :k]
        row_indices = np.arange(end - start)[:, None]
        top_sims = block[row_indices, top]
        # Sort by (-similarity, index) for a deterministic, reproducible order.
        order = np.lexsort((top, -top_sims), axis=1)
        idx_out[start:end] = np.take_along_axis(top, order, axis=1)
        sims_out[start:end] = np.take_along_axis(top_sims, order, axis=1)

    return sims_out, idx_out


__all__ = ["knn"]
