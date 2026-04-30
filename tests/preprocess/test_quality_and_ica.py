"""Tests for quality checks and ICA."""
from __future__ import annotations

import numpy as np
import pytest

from neurex.io.sample import Window
from neurex.preprocess.ica import apply_unmixing, fit_ica, reproject
from neurex.preprocess.quality import (
    amplitude_clipping,
    excessive_amplitude,
    flat_channel,
    standard_quality_check,
)


def _make_window(data: np.ndarray, ch=("A", "B", "C", "D")) -> Window:
    return Window(data=data.astype(np.float32), sampling_rate_hz=250.0, channel_names=ch)


class TestAmplitudeClipping:
    def test_clean_data_no_issues(self):
        rng = np.random.default_rng(0)
        data = rng.standard_normal((500, 4)) * 5.0
        report = amplitude_clipping(_make_window(data), threshold_uv=200.0)
        assert not report.has_errors

    def test_detects_railed_channel(self):
        rng = np.random.default_rng(1)
        data = rng.standard_normal((500, 4)) * 5.0
        # Channel 2 is railed
        data[:, 2] = 250.0
        report = amplitude_clipping(_make_window(data), threshold_uv=200.0)
        assert report.has_errors
        c_issues = report.for_channel("C")
        assert len(c_issues) == 1
        assert c_issues[0].code == "amplitude_clip"


class TestFlatChannel:
    def test_normal_channel_passes(self):
        rng = np.random.default_rng(2)
        data = rng.standard_normal((500, 4)) * 5.0
        report = flat_channel(_make_window(data))
        assert not report.has_errors

    def test_constant_channel_flagged(self):
        rng = np.random.default_rng(3)
        data = rng.standard_normal((500, 4)) * 5.0
        data[:, 1] = 0.0  # flat
        report = flat_channel(_make_window(data))
        assert report.has_errors
        b_issues = report.for_channel("B")
        assert b_issues[0].code == "flat_channel"


class TestExcessiveAmplitude:
    def test_normal_data_passes(self):
        rng = np.random.default_rng(4)
        data = rng.standard_normal((500, 4)) * 30.0  # plausible EEG
        report = excessive_amplitude(_make_window(data), threshold_uv=500.0)
        assert not report.has_warnings

    def test_high_amplitude_warned(self):
        rng = np.random.default_rng(5)
        data = rng.standard_normal((500, 4)) * 5.0
        # Inject a big spike on channel 3
        data[100, 3] = 600.0
        data[101, 3] = -600.0
        report = excessive_amplitude(_make_window(data), threshold_uv=500.0)
        assert report.has_warnings


class TestStandardQualityCheck:
    def test_combines_all_checks(self):
        rng = np.random.default_rng(6)
        data = rng.standard_normal((500, 4)) * 5.0
        # One clipped, one flat, one with big amplitude
        data[:, 0] = 250.0  # clipped
        data[:, 1] = 0.0    # flat
        data[100, 2] = 600.0  # spike
        report = standard_quality_check(_make_window(data))
        assert report.has_errors
        # We should see at least one error per problematic channel.
        codes = {(i.channel, i.code) for i in report.issues}
        assert ("A", "amplitude_clip") in codes
        assert ("B", "flat_channel") in codes


class TestICA:
    def test_unmixing_recovers_independent_sources(self):
        # Mix two independent sources via a known mixing matrix; verify
        # ICA recovers something close (up to permutation and sign).
        rng = np.random.default_rng(7)
        n = 5000
        s1 = np.sign(rng.standard_normal(n))  # bimodal source
        s2 = rng.uniform(-1, 1, n)            # uniform source
        sources = np.stack([s1, s2], axis=1)
        mixing = np.array([[1.0, 0.5], [0.3, 1.2]])
        observed = sources @ mixing.T

        model = fit_ica(observed, n_components=2, random_state=42)
        recovered = apply_unmixing(observed, model)

        # The recovered components should be highly correlated (in
        # absolute value) with the original sources, in some order.
        c00 = abs(np.corrcoef(recovered[:, 0], s1)[0, 1])
        c01 = abs(np.corrcoef(recovered[:, 0], s2)[0, 1])
        c10 = abs(np.corrcoef(recovered[:, 1], s1)[0, 1])
        c11 = abs(np.corrcoef(recovered[:, 1], s2)[0, 1])
        # Either component 0 ~ s1 and component 1 ~ s2, or swapped.
        case_a = c00 > 0.85 and c11 > 0.85
        case_b = c01 > 0.85 and c10 > 0.85
        assert case_a or case_b, f"correlations {c00:.2f},{c01:.2f},{c10:.2f},{c11:.2f}"

    def test_reproject_round_trip(self):
        # Without zeroing any components, reproject should reconstruct
        # the original signal up to numerical precision.
        rng = np.random.default_rng(8)
        x = rng.standard_normal((1000, 4))
        model = fit_ica(x, n_components=4, random_state=0)
        sources = apply_unmixing(x, model)
        reconstructed = reproject(sources, model)
        np.testing.assert_allclose(reconstructed, x, atol=1e-6)

    def test_reproject_with_zeroed_components(self):
        rng = np.random.default_rng(9)
        x = rng.standard_normal((1000, 4))
        model = fit_ica(x, n_components=4, random_state=0)
        sources = apply_unmixing(x, model)
        # Zero out component 0 (i.e. keep components 1, 2, 3)
        cleaned = reproject(sources, model, keep_components=[1, 2, 3])
        # The cleaned signal should differ from the original
        assert not np.allclose(cleaned, x, atol=0.01)

    def test_n_components_validation(self):
        rng = np.random.default_rng(10)
        x = rng.standard_normal((100, 4))
        with pytest.raises(ValueError, match="n_components"):
            fit_ica(x, n_components=10)

    def test_rejects_1d_input(self):
        with pytest.raises(ValueError, match="must be 2D"):
            fit_ica(np.zeros(100))
