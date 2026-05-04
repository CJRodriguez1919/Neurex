"""Benchmarks for Riemannian features.

Geometric mean is the dominant cost in tangent-space classification
because it requires gradient descent on the SPD manifold.
"""
from __future__ import annotations

import numpy as np

from neurex.features.riemannian import geometric_mean, tangent_space_features


def _random_spd_set(n_matrices: int, dim: int, seed: int = 0) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_matrices):
        a = rng.standard_normal((dim, dim))
        out.append(a @ a.T + dim * np.eye(dim))
    return out


def test_geometric_mean_8x8_x40(benchmark):
    matrices = _random_spd_set(40, 8)
    benchmark(geometric_mean, matrices)


def test_geometric_mean_16x16_x40(benchmark):
    matrices = _random_spd_set(40, 16)
    benchmark(geometric_mean, matrices)


def test_tangent_space_8x8_x40(benchmark):
    matrices = _random_spd_set(40, 8)
    ref = geometric_mean(matrices)
    benchmark(tangent_space_features, matrices, ref)
