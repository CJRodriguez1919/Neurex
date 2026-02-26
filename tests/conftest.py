"""Pytest fixtures for Neurex tests."""
from __future__ import annotations

import numpy as np
import pytest

from neurex.io.sample import Window


def _generate_window(
    seed: int,
    sampling_rate_hz: float = 250.0,
    duration_seconds: float = 2.0,
    n_channels: int = 8,
    alpha_freq_hz: float = 10.0,
    alpha_amplitude_uv: float = 12.0,
    noise_amplitude_uv: float = 4.0,
    motor_imagery_class: int | None = None,
) -> Window:
    """Synthesize a plausible EEG window for testing.

    If `motor_imagery_class` is 0 or 1, plant a class-specific
    desynchronization pattern that the motor imagery decoder can learn.
    """
    rng = np.random.default_rng(seed)
    n_samples = round(sampling_rate_hz * duration_seconds)
    t = np.arange(n_samples) / sampling_rate_hz

    data = np.zeros((n_samples, n_channels), dtype=np.float32)
    for c in range(n_channels):
        phase = rng.uniform(0, 2 * np.pi)
        f = alpha_freq_hz + rng.uniform(-0.3, 0.3)
        data[:, c] = alpha_amplitude_uv * np.sin(2 * np.pi * f * t + phase)
        data[:, c] += noise_amplitude_uv * rng.standard_normal(n_samples)

    if motor_imagery_class is not None:
        # Class 0 desynchronizes (suppresses alpha) on the first half of channels.
        # Class 1 desynchronizes on the second half.
        if motor_imagery_class == 0:
            half = n_channels // 2
            data[:, :half] *= 0.3
        elif motor_imagery_class == 1:
            half = n_channels // 2
            data[:, half:] *= 0.3
        else:
            raise ValueError("motor_imagery_class must be 0 or 1 if provided")

    return Window(
        data=data,
        sampling_rate_hz=sampling_rate_hz,
        channel_names=("Fp1", "Fp2", "C3", "C4", "Cz", "P3", "P4", "Oz")[:n_channels],
    )


@pytest.fixture
def alpha_window():
    """A synthetic 2-second window with strong alpha rhythm."""
    return _generate_window(seed=1)


@pytest.fixture
def motor_imagery_dataset():
    """Training set for the motor imagery decoder.

    Returns (windows, labels) with 30 windows per class, deterministically
    generated. The decoder should reach > 80% leave-one-out accuracy on
    this dataset; tests assert on this.
    """
    windows = []
    labels = []
    for i in range(30):
        windows.append(_generate_window(seed=100 + i, motor_imagery_class=0))
        labels.append("left")
    for i in range(30):
        windows.append(_generate_window(seed=200 + i, motor_imagery_class=1))
        labels.append("right")
    return windows, labels


@pytest.fixture
def synth_window_factory():
    """Factory the tests can call with custom parameters."""
    return _generate_window
