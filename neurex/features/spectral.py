"""Feature extraction.

The decoders (motor imagery, focus, etc.) do not consume raw EEG; they
consume features extracted from windows. This module owns the feature
extractors.

Two families of features are implemented here:

  * Band power (Welch's method)
        Splits the signal into a small number of canonical bands
        (delta, theta, alpha, beta, low gamma, high gamma) and reports
        the average power in each band per channel. Robust, fast,
        interpretable. Used by the focus and emotion decoders.

  * CSP (Common Spatial Patterns)
        A supervised spatial filtering technique that finds linear
        combinations of channels that maximize variance for one class
        while minimizing variance for another. Standard in motor
        imagery BCI work since Pfurtscheller (2000). Used by the motor
        imagery decoder.

Other feature families (Riemannian, wavelets) live in their own modules.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import signal

from neurex.io.sample import Window

# Canonical EEG band definitions. These are the bands every neuroscience
# textbook uses; they are not parameters and not configurable here.
EEG_BANDS: dict[str, tuple[float, float]] = {
    "delta": (0.5, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "low_gamma": (30.0, 50.0),
    "high_gamma": (50.0, 80.0),
}


def band_powers(window: Window, bands: dict[str, tuple[float, float]] | None = None) -> np.ndarray:
    """Compute log power per band per channel using Welch's method.

    Returns an array of shape (n_bands, n_channels). The order of bands
    follows the iteration order of the `bands` dict; pass an OrderedDict
    or use the module-level `EEG_BANDS` for stable ordering.

    Log power (not raw power) is returned because EEG power is roughly
    log-normally distributed across subjects and sessions; downstream
    classifiers behave more stably on log values.
    """
    if bands is None:
        bands = EEG_BANDS
    sr = window.sampling_rate_hz
    nperseg = min(window.n_samples, int(sr * 1.0))  # 1-second segments where possible
    freqs, psd = signal.welch(window.data, fs=sr, nperseg=nperseg, axis=0)

    out = np.empty((len(bands), window.n_channels), dtype=np.float32)
    for i, (lo, hi) in enumerate(bands.values()):
        mask = (freqs >= lo) & (freqs < hi)
        if not mask.any():
            out[i] = 0.0
            continue
        # Trapezoidal integration over the band.
        # numpy 2.0+ renames trapz -> trapezoid; accept either.
        trap = getattr(np, "trapezoid", getattr(np, "trapz", None))
        band_power = trap(psd[mask], freqs[mask], axis=0)
        out[i] = np.log(band_power + 1e-12).astype(np.float32)

    return out


@dataclass(slots=True)
class CSPFilters:
    """Fitted CSP spatial filters.

    `filters` has shape (n_channels, n_components). Apply by matrix
    multiplying a window's data: `window.data @ filters` produces
    transformed signals where the first n_components/2 components
    maximize variance for class 0 and the last n_components/2 maximize
    variance for class 1.
    """
    filters: np.ndarray
    n_components: int


def fit_csp(
    windows_a: list[Window],
    windows_b: list[Window],
    n_components: int = 4,
) -> CSPFilters:
    """Fit a Common Spatial Patterns filter bank to a binary classification task.

    Implementation follows Blankertz et al. 2008 (the standard recipe).

    Args:
        windows_a: training windows for class A (e.g., left hand imagery)
        windows_b: training windows for class B (e.g., right hand imagery)
        n_components: number of spatial filters to keep (must be even).
            Half come from the top eigenvalues (favoring class A),
            half from the bottom (favoring class B).

    Returns:
        CSPFilters with `filters` of shape (n_channels, n_components).
    """
    if n_components % 2 != 0:
        raise ValueError(f"n_components must be even, got {n_components}")
    if not windows_a or not windows_b:
        raise ValueError("Both classes need at least one training window")

    n_channels = windows_a[0].n_channels
    if any(w.n_channels != n_channels for w in windows_a + windows_b):
        raise ValueError("All training windows must have the same number of channels")

    cov_a = np.zeros((n_channels, n_channels), dtype=np.float64)
    for w in windows_a:
        x = w.data.astype(np.float64).T  # (n_channels, n_samples)
        c = x @ x.T
        cov_a += c / np.trace(c)
    cov_a /= len(windows_a)

    cov_b = np.zeros((n_channels, n_channels), dtype=np.float64)
    for w in windows_b:
        x = w.data.astype(np.float64).T
        c = x @ x.T
        cov_b += c / np.trace(c)
    cov_b /= len(windows_b)

    # Generalized eigenvalue problem: find W such that cov_a @ W = lambda * (cov_a + cov_b) @ W
    composite = cov_a + cov_b
    # Whiten
    eigvals_w, eigvecs_w = np.linalg.eigh(composite)
    # Numerical floor to avoid division by tiny eigenvalues
    eigvals_w = np.maximum(eigvals_w, 1e-12)
    whitening = eigvecs_w @ np.diag(1.0 / np.sqrt(eigvals_w)) @ eigvecs_w.T

    s_a = whitening @ cov_a @ whitening.T
    eigvals, eigvecs = np.linalg.eigh(s_a)

    # Sort: largest eigenvalues first
    order = np.argsort(eigvals)[::-1]
    eigvecs = eigvecs[:, order]

    # Keep top n/2 and bottom n/2 components
    half = n_components // 2
    selected = np.concatenate([eigvecs[:, :half], eigvecs[:, -half:]], axis=1)

    filters = (whitening.T @ selected).astype(np.float32)
    return CSPFilters(filters=filters, n_components=n_components)


def apply_csp(window: Window, csp: CSPFilters) -> np.ndarray:
    """Project a window through CSP filters and return log-variance features.

    Returns shape (n_components,). This is the standard feature vector
    fed to downstream classifiers (LDA, SVM) in motor imagery BCIs.
    """
    transformed = window.data @ csp.filters  # (n_samples, n_components)
    var = transformed.var(axis=0)
    return np.log(var / var.sum() + 1e-12).astype(np.float32)
