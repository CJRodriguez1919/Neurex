"""Tests for feature extraction."""
from __future__ import annotations

import numpy as np
import pytest

from neurex.features.spectral import EEG_BANDS, apply_csp, band_powers, fit_csp


def test_band_powers_shape(alpha_window):
    powers = band_powers(alpha_window)
    assert powers.shape == (len(EEG_BANDS), alpha_window.n_channels)
    assert powers.dtype == np.float32


def test_band_powers_alpha_band_dominates_for_alpha_signal(alpha_window):
    powers = band_powers(alpha_window)
    # EEG_BANDS order: delta, theta, alpha, beta, low_gamma, high_gamma
    alpha_idx = list(EEG_BANDS.keys()).index("alpha")
    delta_idx = list(EEG_BANDS.keys()).index("delta")
    high_gamma_idx = list(EEG_BANDS.keys()).index("high_gamma")
    # Alpha should be larger than both delta and high_gamma in this window.
    assert (powers[alpha_idx] > powers[delta_idx]).all()
    assert (powers[alpha_idx] > powers[high_gamma_idx]).all()


def test_csp_n_components_must_be_even(motor_imagery_dataset):
    windows, labels = motor_imagery_dataset
    a = [w for w, lbl in zip(windows, labels, strict=False) if lbl == "left"]
    b = [w for w, lbl in zip(windows, labels, strict=False) if lbl == "right"]
    with pytest.raises(ValueError, match="must be even"):
        fit_csp(a, b, n_components=3)


def test_csp_requires_both_classes(motor_imagery_dataset):
    windows, labels = motor_imagery_dataset
    a = [w for w, lbl in zip(windows, labels, strict=False) if lbl == "left"]
    with pytest.raises(ValueError, match="at least one"):
        fit_csp(a, [], n_components=4)


def test_csp_filters_have_correct_shape(motor_imagery_dataset):
    windows, labels = motor_imagery_dataset
    a = [w for w, lbl in zip(windows, labels, strict=False) if lbl == "left"]
    b = [w for w, lbl in zip(windows, labels, strict=False) if lbl == "right"]
    csp = fit_csp(a, b, n_components=4)
    assert csp.filters.shape == (a[0].n_channels, 4)
    assert csp.n_components == 4
    assert csp.filters.dtype == np.float32


def test_csp_features_separate_classes(motor_imagery_dataset):
    """The whole point of CSP: features should differ between classes."""
    windows, labels = motor_imagery_dataset
    a = [w for w, lbl in zip(windows, labels, strict=False) if lbl == "left"]
    b = [w for w, lbl in zip(windows, labels, strict=False) if lbl == "right"]
    csp = fit_csp(a, b, n_components=4)

    feats_a = np.stack([apply_csp(w, csp) for w in a])
    feats_b = np.stack([apply_csp(w, csp) for w in b])

    # The means of the two classes should be different in feature space.
    diff = feats_a.mean(axis=0) - feats_b.mean(axis=0)
    pooled_std = np.sqrt(0.5 * (feats_a.var(axis=0) + feats_b.var(axis=0)))
    # Cohen's-d-like effect size on at least one component should be > 1
    assert np.max(np.abs(diff) / (pooled_std + 1e-9)) > 1.0
