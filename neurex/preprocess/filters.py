"""Real-time signal cleanup.

The pipeline applied to every window before features are extracted:

  1. Notch filter out mains hum (50 Hz EU/AU/Asia, 60 Hz NA/JP)
  2. Bandpass filter to the band of interest (typically 1-40 Hz for
     general work, 8-30 Hz for motor imagery, 0.1-30 Hz for ERP work)
  3. Common Average Reference (CAR) - subtract the mean across channels
     from every channel. Cheap, effective, mandatory for most consumer
     EEG that has noisy reference electrodes.

We use scipy.signal directly. zero-phase `filtfilt` for offline work
(perfect, but introduces non-causal smearing), and stateful `lfilter`
with carried filter state for online streaming (causal, real-time, the
small extra latency is acceptable).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import signal

from neurex.io.sample import Window


@dataclass(slots=True, frozen=True)
class FilterSpec:
    """Description of a filter to apply.

    `order` is the IIR filter order. `bandpass` is (low_hz, high_hz).
    `notch_hz` is the mains frequency to suppress; if None, no notch is
    applied. `q` controls the notch sharpness (higher Q = narrower notch).
    """
    bandpass: tuple[float, float] = (1.0, 40.0)
    notch_hz: float | None = 50.0
    notch_q: float = 30.0
    order: int = 4


def _design_bandpass(
    low_hz: float, high_hz: float, sampling_rate_hz: float, order: int
) -> tuple[np.ndarray, np.ndarray]:
    nyq = sampling_rate_hz / 2.0
    if not (0 < low_hz < high_hz < nyq):
        raise ValueError(
            f"bandpass [{low_hz}, {high_hz}] Hz invalid for sampling rate "
            f"{sampling_rate_hz} Hz (Nyquist = {nyq})"
        )
    return signal.butter(order, [low_hz / nyq, high_hz / nyq], btype="band")


def _design_notch(
    notch_hz: float, sampling_rate_hz: float, q: float
) -> tuple[np.ndarray, np.ndarray]:
    return signal.iirnotch(notch_hz, q, fs=sampling_rate_hz)


def filter_window(window: Window, spec: FilterSpec) -> Window:
    """Apply a notch + bandpass filter to a Window using zero-phase filtfilt.

    This is the offline path. It looks at the whole window, applies the
    filter forward and backward, and returns a new Window. The result
    has no phase distortion but cannot be computed in real time.

    For online streaming, use `OnlineFilter` instead, which keeps state
    between windows.
    """
    data = window.data
    sr = window.sampling_rate_hz

    if spec.notch_hz is not None:
        b, a = _design_notch(spec.notch_hz, sr, spec.notch_q)
        data = signal.filtfilt(b, a, data, axis=0)

    b, a = _design_bandpass(spec.bandpass[0], spec.bandpass[1], sr, spec.order)
    data = signal.filtfilt(b, a, data, axis=0)

    return Window(
        data=data.astype(np.float32),
        sampling_rate_hz=sr,
        channel_names=window.channel_names,
        start_timestamp_seconds=window.start_timestamp_seconds,
        markers=list(window.markers),
    )


def common_average_reference(window: Window) -> Window:
    """Subtract the mean across channels from every channel.

    This is so universally useful that it gets its own helper. It removes
    common-mode noise (mains contamination, drift, anything that affects
    every electrode equally) and is the recommended default reference
    scheme for consumer EEG when you do not have a known-clean reference
    electrode.

    Important: this assumes you have a sensible number of channels. With
    only 1 or 2 electrodes, CAR will null the entire signal. We raise in
    that case.
    """
    if window.n_channels < 4:
        raise ValueError(
            f"common_average_reference needs at least 4 channels; got {window.n_channels}"
        )
    mean = window.data.mean(axis=1, keepdims=True)
    return Window(
        data=(window.data - mean).astype(np.float32),
        sampling_rate_hz=window.sampling_rate_hz,
        channel_names=window.channel_names,
        start_timestamp_seconds=window.start_timestamp_seconds,
        markers=list(window.markers),
    )


class OnlineFilter:
    """Stateful causal filter for streaming.

    Use this when you cannot wait for a full window to apply filtfilt.
    The filter state is preserved across calls so consecutive chunks of
    samples are filtered as if they were one continuous stream.

    >>> f = OnlineFilter(FilterSpec(), sampling_rate_hz=250, n_channels=8)
    >>> filtered_chunk = f.process(chunk)
    """

    def __init__(self, spec: FilterSpec, sampling_rate_hz: float, n_channels: int):
        self.spec = spec
        self.sampling_rate_hz = sampling_rate_hz
        self.n_channels = n_channels

        if spec.notch_hz is not None:
            self._notch_b, self._notch_a = _design_notch(
                spec.notch_hz, sampling_rate_hz, spec.notch_q
            )
            self._notch_zi = np.zeros(
                (max(len(self._notch_a), len(self._notch_b)) - 1, n_channels), dtype=np.float64
            )
        else:
            self._notch_b = self._notch_a = self._notch_zi = None

        self._band_b, self._band_a = _design_bandpass(
            spec.bandpass[0], spec.bandpass[1], sampling_rate_hz, spec.order
        )
        self._band_zi = np.zeros(
            (max(len(self._band_a), len(self._band_b)) - 1, n_channels), dtype=np.float64
        )

    def process(self, chunk: np.ndarray) -> np.ndarray:
        """Filter a (n_samples, n_channels) chunk in-order.

        The returned array has the same shape and dtype.
        """
        if chunk.ndim != 2 or chunk.shape[1] != self.n_channels:
            raise ValueError(
                f"chunk must be (n_samples, {self.n_channels}), got {chunk.shape}"
            )
        x = chunk.astype(np.float64)

        if self._notch_b is not None:
            x, self._notch_zi = signal.lfilter(
                self._notch_b, self._notch_a, x, axis=0, zi=self._notch_zi
            )

        x, self._band_zi = signal.lfilter(
            self._band_b, self._band_a, x, axis=0, zi=self._band_zi
        )

        return x.astype(chunk.dtype)
