"""Tests for shrinkage covariance estimators."""
from __future__ import annotations

import numpy as np
import pytest

from neurex.features.shrinkage import (
    ledoit_wolf_covariance,
    oracle_approximating_shrinkage,
)


class TestLedoitWolf:
    def test_output_is_symmetric(self):
        rng = np.random.default_rng(1)
        x = rng.standard_normal((100, 6))
        cov = ledoit_wolf_covariance(x)
        np.testing.assert_allclose(cov, cov.T, atol=1e-9)

    def test_output_is_positive_definite(self):
        rng = np.random.default_rng(2)
        x = rng.standard_normal((100, 6))
        cov = ledoit_wolf_covariance(x)
        assert np.linalg.eigvalsh(cov).min() > 0

    def test_shrinkage_in_unit_interval(self):
        rng = np.random.default_rng(3)
        x = rng.standard_normal((100, 6))
        _, shrinkage = ledoit_wolf_covariance(x, return_shrinkage=True)
        assert 0.0 <= shrinkage <= 1.0

    def test_low_samples_get_high_shrinkage(self):
        # With few samples, the sample covariance is unreliable, so
        # shrinkage should be high (closer to 1).
        rng = np.random.default_rng(4)
        x_few = rng.standard_normal((10, 8))
        x_many = rng.standard_normal((1000, 8))
        _, s_few = ledoit_wolf_covariance(x_few, return_shrinkage=True)
        _, s_many = ledoit_wolf_covariance(x_many, return_shrinkage=True)
        assert s_few > s_many

    def test_rejects_1d_input(self):
        with pytest.raises(ValueError, match="must be 2D"):
            ledoit_wolf_covariance(np.zeros(10))

    def test_rejects_too_few_samples(self):
        with pytest.raises(ValueError, match="at least 2 samples"):
            ledoit_wolf_covariance(np.zeros((1, 4)))


class TestOAS:
    def test_output_is_symmetric(self):
        rng = np.random.default_rng(5)
        x = rng.standard_normal((100, 6))
        cov = oracle_approximating_shrinkage(x)
        np.testing.assert_allclose(cov, cov.T, atol=1e-9)

    def test_output_is_positive_definite(self):
        rng = np.random.default_rng(6)
        x = rng.standard_normal((100, 6))
        cov = oracle_approximating_shrinkage(x)
        assert np.linalg.eigvalsh(cov).min() > 0

    def test_shrinkage_in_unit_interval(self):
        rng = np.random.default_rng(7)
        x = rng.standard_normal((100, 6))
        _, shrinkage = oracle_approximating_shrinkage(x, return_shrinkage=True)
        assert 0.0 <= shrinkage <= 1.0

    def test_handles_constant_data_gracefully(self):
        # All-zero columns should not crash; shrinkage falls back to 0.
        x = np.zeros((50, 4))
        cov, shrinkage = oracle_approximating_shrinkage(x, return_shrinkage=True)
        assert cov.shape == (4, 4)
        assert shrinkage == 0.0
