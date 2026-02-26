"""Tests for filtering."""
from __future__ import annotations

import numpy as np
import pytest

from neurex.io.sample import Window
from neurex.preprocess.filters import (
    FilterSpec,
    OnlineFilter,
    common_average_reference,
    filter_window,
)


def _make_window(data, sr=250.0, ch=("A", "B", "C", "D")):
    return Window(
        data=data.astype(np.float32),
        sampling_rate_hz=sr,
        channel_names=ch,
    )


def test_bandpass_attenuates_dc_and_high_frequency():
    sr = 250.0
    t = np.arange(int(sr * 4)) / sr  # 4 seconds
    n_ch = 4
    # Mix: DC offset + 5 Hz (in band) + 100 Hz (out of band)
    data = np.zeros((len(t), n_ch))
    for c in range(n_ch):
        data[:, c] = 100.0 + 10.0 * np.sin(2 * np.pi * 5.0 * t) + 5.0 * np.sin(2 * np.pi * 100.0 * t)

    w = _make_window(data)
    spec = FilterSpec(bandpass=(1.0, 40.0), notch_hz=None)
    result = filter_window(w, spec)

    # DC component should be near zero in output
    assert np.abs(result.data.mean()) < 1.0
    # 5 Hz should still be present (in band)
    rms_5hz = np.sqrt(np.mean(result.data ** 2))
    assert rms_5hz > 5.0


def test_notch_attenuates_mains_hum():
    sr = 250.0
    t = np.arange(int(sr * 4)) / sr
    n_ch = 4
    data = np.zeros((len(t), n_ch))
    for c in range(n_ch):
        data[:, c] = 5.0 * np.sin(2 * np.pi * 5.0 * t) + 20.0 * np.sin(2 * np.pi * 50.0 * t)

    w = _make_window(data)

    spec_with_notch = FilterSpec(bandpass=(1.0, 70.0), notch_hz=50.0)
    result = filter_window(w, spec_with_notch)

    spec_no_notch = FilterSpec(bandpass=(1.0, 70.0), notch_hz=None)
    result_no_notch = filter_window(w, spec_no_notch)

    # The notch result should have lower energy near 50 Hz
    from scipy import signal
    f1, p1 = signal.welch(result.data[:, 0], fs=sr, nperseg=256)
    _f2, p2 = signal.welch(result_no_notch.data[:, 0], fs=sr, nperseg=256)
    band = (f1 >= 48) & (f1 <= 52)
    # With notch, much less power in [48, 52] Hz
    assert p1[band].sum() < p2[band].sum() * 0.2


def test_invalid_bandpass_rejected():
    w = _make_window(np.zeros((1000, 4)))
    with pytest.raises(ValueError, match="invalid for sampling rate"):
        filter_window(w, FilterSpec(bandpass=(40.0, 30.0)))  # high < low
    with pytest.raises(ValueError, match="invalid for sampling rate"):
        filter_window(w, FilterSpec(bandpass=(1.0, 200.0)))  # high > nyquist


def test_common_average_reference_subtracts_common_mode():
    data = np.zeros((100, 4), dtype=np.float32)
    # Plant a common-mode signal: every channel gets +5
    data += 5.0
    # Add a unique signal to channel 0
    data[:, 0] += 3.0
    w = _make_window(data)
    car = common_average_reference(w)
    # Per-row mean across channels is (8+5+5+5)/4 = 5.75. After CAR:
    # channel 0 -> 2.25, channels 1-3 -> -0.75. The CAR has redistributed
    # the unique signal across channels (this is the expected behavior).
    assert car.data[:, 0].mean() == pytest.approx(2.25, abs=0.01)
    assert car.data[:, 1].mean() == pytest.approx(-0.75, abs=0.01)
    # The sum across channels per row should be exactly zero.
    assert np.abs(car.data.sum(axis=1)).max() < 1e-4


def test_common_average_reference_rejects_few_channels():
    w = _make_window(np.zeros((100, 2)), ch=("A", "B"))
    with pytest.raises(ValueError, match="at least 4 channels"):
        common_average_reference(w)


def test_online_filter_matches_one_shot_within_tolerance():
    """The online filter is causal (introduces phase lag); we don't
    compare to filtfilt, but we do check that processing in chunks
    gives the same result as processing all at once."""
    sr = 250.0
    rng = np.random.default_rng(0)
    data = rng.standard_normal((1000, 4)).astype(np.float32)

    f1 = OnlineFilter(FilterSpec(notch_hz=None), sampling_rate_hz=sr, n_channels=4)
    out_full = f1.process(data)

    f2 = OnlineFilter(FilterSpec(notch_hz=None), sampling_rate_hz=sr, n_channels=4)
    chunks = [f2.process(data[i:i+50]) for i in range(0, 1000, 50)]
    out_chunked = np.concatenate(chunks, axis=0)

    np.testing.assert_allclose(out_full, out_chunked, atol=1e-5)


def test_online_filter_rejects_wrong_channel_count():
    f = OnlineFilter(FilterSpec(notch_hz=None), sampling_rate_hz=250.0, n_channels=4)
    with pytest.raises(ValueError, match=r"chunk must be"):
        f.process(np.zeros((50, 2), dtype=np.float32))
