"""Ledoit-Wolf shrinkage estimators for EEG covariance.

The sample covariance matrix is the maximum-likelihood estimate of the
true covariance, but it has a known problem: with finite samples, its
eigenvalue distribution is biased. Large eigenvalues are too large and
small eigenvalues are too small (the "Marchenko-Pastur" effect). This is
particularly bad for short windows, which is exactly what online BCI
pipelines work with.

Ledoit and Wolf (2004) proposed a shrinkage estimator that interpolates
between the sample covariance and a structured target (typically the
identity matrix scaled to match the sample variance). The optimal
shrinkage intensity has a closed-form expression. The result is
better-conditioned, has lower estimation error, and improves downstream
classification.

This module provides:

  * `ledoit_wolf_covariance`: the standard L-W shrinkage estimator
  * `oracle_approximating_shrinkage`: the OAS variant (Chen et al. 2010),
    which converges to the optimal shrinkage faster when the true
    covariance is close to the structured target

References:
    Ledoit O, Wolf M (2004). A well-conditioned estimator for
    large-dimensional covariance matrices. J. Multivariate Analysis 88(2).
    https://doi.org/10.1016/S0047-259X(03)00096-4

    Chen Y, Wiesel A, Eldar YC, Hero AO (2010). Shrinkage Algorithms for
    MMSE Covariance Estimation. IEEE Trans. Signal Processing 58(10).
    https://doi.org/10.1109/TSP.2010.2053029
"""
from __future__ import annotations

import numpy as np


def ledoit_wolf_covariance(
    samples: np.ndarray,
    return_shrinkage: bool = False,
) -> np.ndarray | tuple[np.ndarray, float]:
    """Estimate covariance with Ledoit-Wolf shrinkage toward scaled identity.

    Args:
        samples: shape (n_samples, n_channels), the data matrix
        return_shrinkage: if True, return (covariance, shrinkage_coefficient)

    Returns:
        Shrunk covariance matrix of shape (n_channels, n_channels), or a
        tuple of (covariance, shrinkage) if return_shrinkage=True.
        The shrinkage is in [0, 1]; 0 means no shrinkage, 1 means full
        shrinkage to the identity.
    """
    if samples.ndim != 2:
        raise ValueError(f"samples must be 2D (n_samples, n_channels), got {samples.shape}")
    n_samples, n_channels = samples.shape
    if n_samples < 2:
        raise ValueError(f"need at least 2 samples for covariance, got {n_samples}")

    x = samples.astype(np.float64)
    x = x - x.mean(axis=0, keepdims=True)
    sample_cov = (x.T @ x) / n_samples

    # The shrinkage target is mu * I, where mu = trace(S) / p
    mu = np.trace(sample_cov) / n_channels
    target = mu * np.eye(n_channels)

    # Squared Frobenius distance from sample to target
    delta_sq = np.sum((sample_cov - target) ** 2)

    # Estimate of the asymptotic variance of the sample covariance
    # (this is the Ledoit-Wolf "pi" quantity)
    x2 = x ** 2
    pi_matrix = (x2.T @ x2) / n_samples - sample_cov ** 2
    pi = np.sum(pi_matrix)

    # Optimal shrinkage intensity (clipped to [0, 1])
    shrinkage = 0.0 if delta_sq <= 0 else max(0.0, min(1.0, pi / (n_samples * delta_sq)))

    shrunk = (1 - shrinkage) * sample_cov + shrinkage * target

    if return_shrinkage:
        return shrunk, float(shrinkage)
    return shrunk


def oracle_approximating_shrinkage(
    samples: np.ndarray,
    return_shrinkage: bool = False,
) -> np.ndarray | tuple[np.ndarray, float]:
    """Oracle Approximating Shrinkage (OAS) covariance estimator.

    OAS is similar to L-W but its shrinkage intensity is derived
    differently and is better-suited when the true covariance is
    approximately a scaled identity (which is more often true than one
    might think for centered, normalized EEG features).

    For the rationale and full derivation see Chen et al. 2010.
    """
    if samples.ndim != 2:
        raise ValueError(f"samples must be 2D, got {samples.shape}")
    n_samples, n_channels = samples.shape
    if n_samples < 2:
        raise ValueError(f"need at least 2 samples, got {n_samples}")

    x = samples.astype(np.float64)
    x = x - x.mean(axis=0, keepdims=True)
    sample_cov = (x.T @ x) / n_samples

    mu = np.trace(sample_cov) / n_channels
    trace_sample_sq = np.trace(sample_cov @ sample_cov)
    numerator = (1.0 - 2.0 / n_channels) * trace_sample_sq + np.trace(sample_cov) ** 2
    denominator = (
        (n_samples + 1.0 - 2.0 / n_channels) * trace_sample_sq
        - (np.trace(sample_cov) ** 2) / n_channels
    )
    # NOTE: The denominator can be zero or near-zero if the sample
    # covariance is exactly proportional to the identity. In that case
    # any shrinkage intensity gives the same result and we pick 0.
    shrinkage = 0.0 if abs(denominator) < 1e-12 else max(0.0, min(1.0, numerator / denominator))

    target = mu * np.eye(n_channels)
    shrunk = (1 - shrinkage) * sample_cov + shrinkage * target

    if return_shrinkage:
        return shrunk, float(shrinkage)
    return shrunk
