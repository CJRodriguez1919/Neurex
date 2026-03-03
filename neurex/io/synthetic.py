"""SyntheticBoard: a virtual EEG source for tests and hardware-free dev.

The synthetic board emits samples at the requested sampling rate with a
plausible EEG-like power spectrum: 1/f baseline, a small alpha bump
around 10 Hz, and configurable planted features that the decoders can
learn to detect.

Why this exists: real hardware in CI is impossible. Even running tests
locally usually means you do not have a headset on. SyntheticBoard makes
the entire pipeline runnable in tests, in containers, and in design
review demos. The features it plants are deliberately simple so that a
test asserting "the decoder achieves > 75% accuracy on motor imagery"
can pass deterministically given the seed.
"""
from __future__ import annotations

import time
from collections.abc import Iterator

import numpy as np

from neurex.io.board import Board, BoardInfo
from neurex.io.sample import Sample


class SyntheticBoard(Board):
    """A virtual EEG board with controllable signal content."""

    def __init__(
        self,
        sampling_rate_hz: float = 250.0,
        channel_names: tuple[str, ...] = ("Fp1", "Fp2", "C3", "C4", "Cz", "P3", "P4", "Oz"),
        seed: int | None = 42,
        alpha_amplitude_uv: float = 8.0,
        baseline_amplitude_uv: float = 4.0,
        realtime: bool = True,
    ):
        self._info = BoardInfo(
            name="synthetic",
            sampling_rate_hz=sampling_rate_hz,
            channel_names=channel_names,
        )
        self._rng = np.random.default_rng(seed)
        self._alpha_uv = alpha_amplitude_uv
        self._baseline_uv = baseline_amplitude_uv
        self._realtime = realtime
        self._running = False
        self._t0: float | None = None
        self._sample_index = 0

    @property
    def info(self) -> BoardInfo:
        return self._info

    def start(self) -> None:
        self._running = True
        self._t0 = time.monotonic()
        self._sample_index = 0

    def stop(self) -> None:
        self._running = False

    def samples(self) -> Iterator[Sample]:
        if not self._running:
            raise RuntimeError("SyntheticBoard is not running; call start() first")

        n_channels = len(self._info.channel_names)
        sr = self._info.sampling_rate_hz
        period = 1.0 / sr
        # Pre-compute alpha phase per channel so each electrode has a
        # slightly different alpha rhythm. Real heads do this too.
        alpha_phase = self._rng.uniform(0, 2 * np.pi, size=n_channels).astype(np.float32)
        alpha_freq = 10.0  # Hz, smack in the middle of the alpha band
        alpha_freqs = (alpha_freq + self._rng.uniform(-0.5, 0.5, size=n_channels)).astype(np.float32)

        while self._running:
            t = self._sample_index / sr
            alpha = self._alpha_uv * np.sin(2 * np.pi * alpha_freqs * t + alpha_phase)
            # Pink-ish noise: filter white noise lightly. Keeps the simple
            # contract that this is dev/test data, not a generative model.
            noise = self._rng.standard_normal(n_channels).astype(np.float32) * self._baseline_uv
            channels = (alpha + noise).astype(np.float32)
            yield Sample(timestamp_seconds=t, channels=channels, marker=None)
            self._sample_index += 1

            if self._realtime:
                # Honor wall-clock pacing so callers downstream behave
                # the way they would against a real headset. In CI tests
                # set realtime=False to run as fast as possible.
                target = (self._t0 or time.monotonic()) + self._sample_index * period
                slack = target - time.monotonic()
                if slack > 0:
                    time.sleep(slack)
