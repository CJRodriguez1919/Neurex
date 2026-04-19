"""Tests for Filter Bank CSP."""
from __future__ import annotations

import numpy as np
import pytest

from neurex.features.fbcsp import FBCSP, default_filter_bank


class TestDefaultFilterBank:
    def test_canonical_bank_has_9_subbands(self):
        # Ang et al. 2008 used 9 sub-bands of 4 Hz each from 4-40 Hz
        bands = default_filter_bank()
        assert len(bands) == 9
        assert bands[0].low_hz == 4.0
        assert bands[0].high_hz == 8.0
        assert bands[-1].high_hz == 40.0

    def test_widths_consistent(self):
        bands = default_filter_bank(width_hz=2.0)
        for b in bands:
            assert b.high_hz - b.low_hz == pytest.approx(2.0)

    def test_overlap_supported(self):
        # 4 Hz wide, 2 Hz overlap -> step 2 Hz
        bands = default_filter_bank(low_hz=4.0, high_hz=20.0, width_hz=4.0, overlap_hz=2.0)
        # First: 4-8, then 6-10, 8-12, 10-14, 12-16, 14-18, 16-20
        assert len(bands) == 7
        assert bands[1].low_hz == 6.0

    def test_overlap_must_be_less_than_width(self):
        with pytest.raises(ValueError, match="must be less than"):
            default_filter_bank(width_hz=4.0, overlap_hz=4.0)


class TestFBCSPFitting:
    def test_fit_requires_two_classes(self, motor_imagery_dataset):
        windows, _ = motor_imagery_dataset
        fbcsp = FBCSP(n_components_per_band=2, k_features=4)
        with pytest.raises(ValueError, match="binary"):
            fbcsp.fit(windows, ["left"] * len(windows))

    def test_fit_rejects_mismatched_lengths(self, motor_imagery_dataset):
        windows, labels = motor_imagery_dataset
        fbcsp = FBCSP(n_components_per_band=2, k_features=4)
        with pytest.raises(ValueError, match="same length"):
            fbcsp.fit(windows, labels[:-5])

    def test_transform_before_fit_raises(self, alpha_window):
        fbcsp = FBCSP()
        with pytest.raises(RuntimeError, match="not fitted"):
            fbcsp.transform(alpha_window)

    def test_transform_returns_k_features(self, motor_imagery_dataset):
        windows, labels = motor_imagery_dataset
        # Use a small bank to keep test fast
        bank = default_filter_bank(low_hz=4.0, high_hz=20.0, width_hz=4.0)
        fbcsp = FBCSP(n_components_per_band=2, k_features=4, bands=bank)
        fbcsp.fit(windows, labels)
        feats = fbcsp.transform(windows[0])
        assert feats.shape == (4,)
        assert feats.dtype == np.float32

    def test_transform_batch(self, motor_imagery_dataset):
        windows, labels = motor_imagery_dataset
        bank = default_filter_bank(low_hz=4.0, high_hz=20.0, width_hz=4.0)
        fbcsp = FBCSP(n_components_per_band=2, k_features=4, bands=bank)
        fbcsp.fit(windows, labels)
        feats = fbcsp.transform_batch(windows[:5])
        assert feats.shape == (5, 4)

    def test_selected_indices_are_unique_and_in_range(self, motor_imagery_dataset):
        windows, labels = motor_imagery_dataset
        bank = default_filter_bank(low_hz=4.0, high_hz=20.0, width_hz=4.0)
        n_comp = 2
        fbcsp = FBCSP(n_components_per_band=n_comp, k_features=6, bands=bank)
        fbcsp.fit(windows, labels)
        idx = fbcsp.model.selected_feature_indices
        assert len(set(idx.tolist())) == len(idx), "indices are not unique"
        assert idx.min() >= 0
        assert idx.max() < len(bank) * n_comp

    def test_k_clamped_to_total_features(self, motor_imagery_dataset):
        windows, labels = motor_imagery_dataset
        bank = default_filter_bank(low_hz=4.0, high_hz=12.0, width_hz=4.0)
        # 2 bands * 2 components = 4 features. k=10 must be clamped.
        fbcsp = FBCSP(n_components_per_band=2, k_features=10, bands=bank)
        fbcsp.fit(windows, labels)
        assert fbcsp.model.selected_k == 4
