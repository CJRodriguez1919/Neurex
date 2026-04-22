"""Tests for Riemannian-geometry features."""
from __future__ import annotations

import numpy as np
import pytest

from neurex.features.riemannian import (
    TangentSpaceMapper,
    geometric_mean,
    riemann_distance,
    tangent_space_features,
    trial_covariance,
)


def _random_spd(n: int, rng: np.random.Generator) -> np.ndarray:
    """Generate a random SPD matrix of size n x n."""
    a = rng.standard_normal((n, n))
    return a @ a.T + n * np.eye(n)


class TestTrialCovariance:
    def test_returns_square_symmetric(self, alpha_window):
        cov = trial_covariance(alpha_window)
        n = alpha_window.n_channels
        assert cov.shape == (n, n)
        assert np.allclose(cov, cov.T)

    def test_is_positive_definite(self, alpha_window):
        cov = trial_covariance(alpha_window)
        eigvals = np.linalg.eigvalsh(cov)
        assert (eigvals > 0).all(), f"min eigenvalue {eigvals.min()}"

    def test_trace_normalization(self, alpha_window):
        cov = trial_covariance(alpha_window, regularization=0)
        # With zero regularization, trace = 1
        assert np.trace(cov) == pytest.approx(1.0, abs=1e-9)

    def test_regularization_added(self, alpha_window):
        cov = trial_covariance(alpha_window, regularization=1.0)
        # With regularization=1.0 and 8 channels, the diagonal gets +1/8
        # added on top of trace-1 covariance, so trace should be ~ 1 + 1
        assert np.trace(cov) == pytest.approx(2.0, abs=1e-9)


class TestRiemannDistance:
    def test_distance_to_self_is_zero(self):
        rng = np.random.default_rng(1)
        a = _random_spd(4, rng)
        d = riemann_distance(a, a)
        assert d == pytest.approx(0.0, abs=1e-7)

    def test_distance_is_symmetric(self):
        rng = np.random.default_rng(2)
        a = _random_spd(4, rng)
        b = _random_spd(4, rng)
        d_ab = riemann_distance(a, b)
        d_ba = riemann_distance(b, a)
        assert d_ab == pytest.approx(d_ba, abs=1e-7)

    def test_distance_is_positive_for_distinct_matrices(self):
        rng = np.random.default_rng(3)
        a = _random_spd(4, rng)
        b = _random_spd(4, rng)
        assert riemann_distance(a, b) > 0


class TestGeometricMean:
    def test_mean_of_single_matrix_is_itself(self):
        rng = np.random.default_rng(4)
        a = _random_spd(4, rng)
        mean = geometric_mean([a])
        np.testing.assert_allclose(mean, a)

    def test_mean_of_two_identical_is_that_matrix(self):
        rng = np.random.default_rng(5)
        a = _random_spd(4, rng)
        mean = geometric_mean([a, a, a])
        np.testing.assert_allclose(mean, a, atol=1e-6)

    def test_mean_minimizes_distance(self):
        # The Frechet mean should minimize sum of squared Riemannian
        # distances. Spot-check: the mean's total distance should be
        # less than that of a randomly chosen matrix from the set.
        rng = np.random.default_rng(6)
        matrices = [_random_spd(4, rng) for _ in range(8)]
        mean = geometric_mean(matrices)

        d_mean = sum(riemann_distance(mean, m) ** 2 for m in matrices)
        d_arbitrary = sum(riemann_distance(matrices[0], m) ** 2 for m in matrices)
        assert d_mean < d_arbitrary

    def test_empty_input_raises(self):
        with pytest.raises(ValueError, match="empty"):
            geometric_mean([])


class TestTangentSpaceFeatures:
    def test_feature_dimensionality(self):
        rng = np.random.default_rng(7)
        n_ch = 6
        matrices = [_random_spd(n_ch, rng) for _ in range(5)]
        ref = geometric_mean(matrices)
        feats = tangent_space_features(matrices, ref)
        # Upper-triangle of a 6x6 symmetric matrix has 21 entries
        assert feats.shape == (5, 21)

    def test_feature_at_reference_is_zero(self):
        # Tangent at the reference itself is the zero matrix; its
        # vectorization should be all zeros.
        rng = np.random.default_rng(8)
        ref = _random_spd(5, rng)
        feats = tangent_space_features([ref], ref)
        np.testing.assert_allclose(feats[0], np.zeros(15), atol=1e-7)


class TestTangentSpaceMapper:
    def test_fit_transform_shape(self):
        rng = np.random.default_rng(9)
        matrices = [_random_spd(4, rng) for _ in range(10)]
        mapper = TangentSpaceMapper()
        feats = mapper.fit_transform(matrices)
        # 4x4 upper triangle has 10 entries
        assert feats.shape == (10, 10)

    def test_transform_before_fit_raises(self):
        rng = np.random.default_rng(10)
        matrices = [_random_spd(4, rng) for _ in range(3)]
        mapper = TangentSpaceMapper()
        with pytest.raises(RuntimeError, match="not fitted"):
            mapper.transform(matrices)
