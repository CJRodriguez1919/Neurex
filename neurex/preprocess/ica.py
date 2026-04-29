"""Independent Component Analysis via FastICA.

ICA decomposes a multichannel signal into statistically independent
components. In EEG it is the standard tool for separating brain activity
from non-brain artifacts (eye blinks, muscle, line noise) so the
artifact components can be rejected and the remaining components
reprojected to give a cleaner signal.

This module implements the FastICA algorithm of Hyvarinen (1999), which
is the dominant choice for offline EEG artifact removal. The algorithm
maximizes non-Gaussianity of each component's distribution, using the
g(u) = tanh(u) contrast function (the standard choice).

We deliberately do not include ICA in the default real-time pipeline
because:

  1. ICA needs at least 10x more time samples than channels to converge.
     For a 32-channel recording, that means at least 32*10/sr = 1.3
     seconds per fit at 250 Hz, which fits in a calibration window but
     not a real-time stride.
  2. Component selection (which components are artifact vs brain) is
     hard to automate reliably. Most production BCI systems run ICA
     during calibration, manually flag artifact components once, then
     apply the resulting unmixing matrix online for the rest of the
     session.

This module provides the ICA fit step. A separate `apply_unmixing`
function applies a pre-fit unmixing matrix to live data, which is what
the online pipeline does.

References:
    Hyvarinen A (1999). Fast and robust fixed-point algorithms for
    independent component analysis. IEEE Trans Neural Networks 10(3).
    https://doi.org/10.1109/72.761722

    Delorme A, Sejnowski T, Makeig S (2007). Enhanced detection of
    artifacts in EEG data using higher-order statistics and independent
    component analysis. NeuroImage 34.

Implementation notes:
    For production use, the sklearn FastICA implementation is more
    feature-complete than this one (it handles the n_components <
    n_channels case via PCA whitening, supports more contrast functions,
    and has been hardened against more edge cases). We provide our own
    implementation because:
      - It is small and readable, useful for understanding what ICA
        actually does
      - It avoids a hard sklearn version dependency for this specific
        feature
      - It is good enough for the typical EEG case
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(slots=True)
class ICAModel:
    """A fitted ICA model.

    To project source components back to channel space:
        signal_clean = (mixing @ S.T).T
    where S is the (n_samples, n_components) source signal.

    To project from channel space to component space (unmix):
        S = (signal @ unmixing.T)
    """
    unmixing: np.ndarray  # (n_components, n_channels)
    mixing: np.ndarray    # (n_channels, n_components)
    mean: np.ndarray      # (n_channels,) - subtracted before unmixing
    whitening: np.ndarray # (n_components, n_channels) PCA whitening matrix
    n_iter: int


def _g_tanh(u: np.ndarray, alpha: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Logistic / tanh contrast: g(u) = tanh(alpha*u), g'(u) = alpha*(1 - tanh^2)."""
    gu = np.tanh(alpha * u)
    g_prime = alpha * (1.0 - gu ** 2)
    return gu, g_prime


def _whiten(x: np.ndarray, n_components: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """PCA whitening: project x to a space where its covariance is identity.

    Returns (whitened_data, whitening_matrix, mean).
    """
    mean = x.mean(axis=0)
    centered = x - mean
    cov = (centered.T @ centered) / centered.shape[0]
    eigvals, eigvecs = np.linalg.eigh(cov)
    # Sort descending
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]
    eigvals = eigvals[:n_components]
    eigvecs = eigvecs[:, :n_components]
    eigvals = np.maximum(eigvals, 1e-10)
    whitening = (eigvecs / np.sqrt(eigvals)).T  # (n_components, n_channels)
    whitened = centered @ whitening.T
    return whitened, whitening, mean


def fit_ica(
    signal: np.ndarray,
    n_components: int | None = None,
    max_iter: int = 200,
    tol: float = 1e-5,
    random_state: int | None = None,
) -> ICAModel:
    """Fit FastICA on a multichannel signal.

    Args:
        signal: shape (n_samples, n_channels)
        n_components: number of components to extract. Default n_channels.
        max_iter: maximum iterations of the fixed-point algorithm
        tol: convergence tolerance on cosine similarity of W between iterations
        random_state: seed for the random initial unmixing matrix

    Returns:
        ICAModel with unmixing/mixing matrices.
    """
    if signal.ndim != 2:
        raise ValueError(f"signal must be 2D (n_samples, n_channels), got {signal.shape}")
    n_samples, n_channels = signal.shape
    if n_components is None:
        n_components = n_channels
    if n_components > n_channels:
        raise ValueError(f"n_components ({n_components}) > n_channels ({n_channels})")

    x = signal.astype(np.float64)
    whitened, whitening, mean = _whiten(x, n_components)
    # whitened shape: (n_samples, n_components)
    rng = np.random.default_rng(random_state)
    W = rng.standard_normal((n_components, n_components))
    # Symmetric orthogonalization of initial W
    W = _symmetric_decorr(W)

    n_iter = 0
    for iteration in range(1, max_iter + 1):
        n_iter = iteration
        # Compute Y = W @ X.T, shape (n_components, n_samples)
        Y = W @ whitened.T
        gY, gY_prime = _g_tanh(Y)
        # Update rule: W_new = (gY @ X) / n_samples - mean(gY_prime) * W
        new_W = (gY @ whitened) / n_samples - gY_prime.mean(axis=1, keepdims=True) * W
        new_W = _symmetric_decorr(new_W)
        # Convergence: max absolute cosine similarity between rows of W and new_W
        delta = np.max(np.abs(np.abs((new_W * W).sum(axis=1)) - 1.0))
        W = new_W
        if delta < tol:
            break

    # The full unmixing in original signal space: W @ whitening
    unmixing = W @ whitening  # (n_components, n_channels)
    # The mixing is the pseudoinverse
    mixing = np.linalg.pinv(unmixing)  # (n_channels, n_components)

    return ICAModel(
        unmixing=unmixing,
        mixing=mixing,
        mean=mean,
        whitening=whitening,
        n_iter=n_iter,
    )


def _symmetric_decorr(W: np.ndarray) -> np.ndarray:
    """Symmetric decorrelation: W <- (W W^T)^(-1/2) W."""
    s, U = np.linalg.eigh(W @ W.T)
    s = np.maximum(s, 1e-12)
    return (U * (1.0 / np.sqrt(s))) @ U.T @ W


def apply_unmixing(signal: np.ndarray, model: ICAModel) -> np.ndarray:
    """Project a signal into ICA component space using a pre-fit unmixing matrix.

    Returns shape (n_samples, n_components).
    """
    centered = signal - model.mean
    return (model.unmixing @ centered.T).T


def reproject(
    sources: np.ndarray,
    model: ICAModel,
    keep_components: list[int] | None = None,
) -> np.ndarray:
    """Reproject component-space sources back to channel space.

    If keep_components is provided, zero out all other components before
    reprojection (this is how artifact removal works: zero the components
    you identified as artifact, then mix back).

    Args:
        sources: shape (n_samples, n_components)
        model: the fitted ICAModel
        keep_components: indices of components to keep; others are zeroed

    Returns:
        Reconstructed signal of shape (n_samples, n_channels), with mean
        added back.
    """
    src = sources.copy()
    if keep_components is not None:
        mask = np.zeros(src.shape[1], dtype=bool)
        mask[keep_components] = True
        src[:, ~mask] = 0
    reconstructed = (model.mixing @ src.T).T + model.mean
    return reconstructed
