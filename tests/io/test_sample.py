"""Tests for Sample and Window."""
from __future__ import annotations

import numpy as np
import pytest

from neurex.io.sample import Sample, Window


class TestSample:
    def test_channels_coerced_to_float32(self):
        s = Sample(timestamp_seconds=0.0, channels=np.array([1.0, 2.0], dtype=np.float64))
        assert s.channels.dtype == np.float32

    def test_marker_is_optional(self):
        s = Sample(timestamp_seconds=0.0, channels=np.zeros(4, dtype=np.float32))
        assert s.marker is None


class TestWindow:
    def test_shape_validation(self):
        # 1D data is rejected
        with pytest.raises(ValueError, match="must be 2D"):
            Window(
                data=np.zeros(100, dtype=np.float32),
                sampling_rate_hz=250.0,
                channel_names=["A"],
            )

    def test_channel_count_must_match(self):
        with pytest.raises(ValueError, match="Channel mismatch"):
            Window(
                data=np.zeros((100, 3), dtype=np.float32),
                sampling_rate_hz=250.0,
                channel_names=["A", "B"],  # only 2 channels
            )

    def test_sampling_rate_must_be_positive(self):
        with pytest.raises(ValueError, match="must be positive"):
            Window(
                data=np.zeros((100, 2), dtype=np.float32),
                sampling_rate_hz=-1.0,
                channel_names=["A", "B"],
            )

    def test_basic_properties(self):
        w = Window(
            data=np.zeros((250, 4), dtype=np.float32),
            sampling_rate_hz=125.0,
            channel_names=["A", "B", "C", "D"],
        )
        assert w.n_samples == 250
        assert w.n_channels == 4
        assert w.duration_seconds == pytest.approx(2.0)

    def test_channel_lookup(self):
        data = np.arange(8, dtype=np.float32).reshape(2, 4)
        w = Window(
            data=data,
            sampling_rate_hz=250.0,
            channel_names=["A", "B", "C", "D"],
        )
        np.testing.assert_array_equal(w.channel("C"), [2.0, 6.0])

    def test_unknown_channel_raises(self):
        w = Window(
            data=np.zeros((10, 2), dtype=np.float32),
            sampling_rate_hz=250.0,
            channel_names=["A", "B"],
        )
        with pytest.raises(KeyError):
            w.channel("Cz")

    def test_slice_seconds_returns_correct_subwindow(self):
        # 4 seconds of data at 250 Hz = 1000 samples
        data = np.arange(1000 * 2, dtype=np.float32).reshape(1000, 2)
        w = Window(
            data=data, sampling_rate_hz=250.0, channel_names=["A", "B"],
            start_timestamp_seconds=10.0,
        )
        sub = w.slice_seconds(1.0, 3.0)
        assert sub.n_samples == 500
        assert sub.duration_seconds == pytest.approx(2.0)
        assert sub.start_timestamp_seconds == pytest.approx(11.0)

    def test_slice_carries_markers_correctly(self):
        data = np.zeros((1000, 2), dtype=np.float32)
        w = Window(
            data=data, sampling_rate_hz=250.0, channel_names=["A", "B"],
            markers=[(50, 1), (300, 2), (800, 3)],
        )
        # Slice [1.0, 3.0) -> samples [250, 750)
        sub = w.slice_seconds(1.0, 3.0)
        # marker at 300 lands at index 50 in the sub-window; others are dropped
        assert sub.markers == [(50, 2)]

    def test_slice_seconds_invalid_range(self):
        w = Window(
            data=np.zeros((100, 2), dtype=np.float32),
            sampling_rate_hz=100.0,
            channel_names=["A", "B"],
        )
        with pytest.raises(ValueError, match="out of range"):
            w.slice_seconds(-0.1, 0.5)
        with pytest.raises(ValueError, match="out of range"):
            w.slice_seconds(0.0, 5.0)
        with pytest.raises(ValueError, match="out of range"):
            w.slice_seconds(0.5, 0.5)

    def test_data_coerced_to_float32(self):
        data = np.zeros((10, 2), dtype=np.float64)
        w = Window(data=data, sampling_rate_hz=100.0, channel_names=["A", "B"])
        assert w.data.dtype == np.float32
