"""Core data structures for EEG samples and windows.

Every layer of Neurex passes around two types: `Sample` for individual
electrode readings at a moment in time, and `Window` for a fixed-length
slice of samples that the feature extractors and decoders operate on.

These are deliberately plain dataclasses with no pandas dependency. The
core hot path needs to allocate cheaply and run inside a streaming loop
that may receive 250-1000 samples per second from the headset. Pandas
DataFrames are too heavy for that. Users who want pandas can convert at
the application layer with `Window.to_dataframe()`.

The numeric backing is numpy arrays in float32. Float32 is enough
precision for any consumer EEG hardware (24-bit ADC at most), and using
float64 doubles memory pressure for no benefit downstream.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np


@dataclass(slots=True, frozen=True)
class Sample:
    """A single instant of multi-channel EEG."""

    timestamp_seconds: float
    """Monotonic seconds since the recording started."""

    channels: np.ndarray
    """Shape (n_channels,), microvolts, float32."""

    marker: int | None = None
    """Optional event marker (e.g., stimulus onset, button press)."""

    def __post_init__(self) -> None:
        if self.channels.dtype != np.float32:
            object.__setattr__(self, "channels", self.channels.astype(np.float32))


@dataclass(slots=True)
class Window:
    """A fixed-length slice of samples ready for feature extraction.

    The convention is that the leading axis is samples and the trailing
    axis is channels. This matches MNE-Python and most academic BCI
    pipelines. It is the OPPOSITE of how some hardware SDKs (notably
    OpenBCI's raw stream) emit data, so we transpose at the IO boundary.
    """

    data: np.ndarray
    """Shape (n_samples, n_channels), microvolts, float32."""

    sampling_rate_hz: float
    """Number of samples per second per channel."""

    channel_names: Sequence[str]
    """Names of each channel in column order (e.g., 'C3', 'C4', 'Cz')."""

    start_timestamp_seconds: float = 0.0
    """Monotonic seconds since the recording started."""

    markers: list[tuple[int, int]] = field(default_factory=list)
    """List of (sample_index, marker_value) pairs inside this window."""

    def __post_init__(self) -> None:
        if self.data.ndim != 2:
            raise ValueError(f"Window data must be 2D, got shape {self.data.shape}")
        if self.data.shape[1] != len(self.channel_names):
            raise ValueError(
                f"Channel mismatch: data has {self.data.shape[1]} columns, "
                f"channel_names has {len(self.channel_names)} entries"
            )
        if self.data.dtype != np.float32:
            self.data = self.data.astype(np.float32)
        if self.sampling_rate_hz <= 0:
            raise ValueError(f"Sampling rate must be positive, got {self.sampling_rate_hz}")

    @property
    def n_samples(self) -> int:
        return self.data.shape[0]

    @property
    def n_channels(self) -> int:
        return self.data.shape[1]

    @property
    def duration_seconds(self) -> float:
        return self.n_samples / self.sampling_rate_hz

    def channel(self, name: str) -> np.ndarray:
        """Return the column for the named channel as a 1D view."""
        try:
            idx = self.channel_names.index(name)
        except ValueError as exc:
            raise KeyError(f"channel {name!r} not in {list(self.channel_names)}") from exc
        return self.data[:, idx]

    def slice_seconds(self, start: float, stop: float) -> Window:
        """Return a sub-window covering [start, stop) seconds inside this window."""
        if start < 0 or stop > self.duration_seconds or start >= stop:
            raise ValueError(
                f"slice_seconds [{start}, {stop}) is out of range or empty "
                f"for window of duration {self.duration_seconds:.3f}s"
            )
        i0 = round(start * self.sampling_rate_hz)
        i1 = round(stop * self.sampling_rate_hz)
        sub_markers = [(idx - i0, val) for idx, val in self.markers if i0 <= idx < i1]
        return Window(
            data=self.data[i0:i1].copy(),
            sampling_rate_hz=self.sampling_rate_hz,
            channel_names=self.channel_names,
            start_timestamp_seconds=self.start_timestamp_seconds + start,
            markers=sub_markers,
        )
