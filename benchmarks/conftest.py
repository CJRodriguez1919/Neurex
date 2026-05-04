"""Shared fixtures for benchmarks."""
from __future__ import annotations

import numpy as np
import pytest

from neurex.io.sample import Window


@pytest.fixture
def short_window() -> Window:
    rng = np.random.default_rng(0)
    data = rng.standard_normal((250, 8)).astype(np.float32) * 30.0
    return Window(
        data=data,
        sampling_rate_hz=250.0,
        channel_names=tuple(f"ch{i}" for i in range(8)),
    )


@pytest.fixture
def long_window() -> Window:
    rng = np.random.default_rng(0)
    data = rng.standard_normal((2500, 16)).astype(np.float32) * 30.0
    return Window(
        data=data,
        sampling_rate_hz=250.0,
        channel_names=tuple(f"ch{i}" for i in range(16)),
    )


@pytest.fixture
def motor_imagery_training_set() -> tuple[list[Window], list[str]]:
    """40-trial 8-channel binary motor imagery training set."""
    rng = np.random.default_rng(42)
    windows: list[Window] = []
    labels: list[str] = []
    for i in range(20):
        # Class A: variance peak on channels 2, 3
        data = rng.standard_normal((500, 8)).astype(np.float32) * 5.0
        data[:, 2:4] *= 3.0
        windows.append(Window(
            data=data, sampling_rate_hz=250.0,
            channel_names=tuple(f"ch{j}" for j in range(8)),
        ))
        labels.append("left")
        # Class B: variance peak on channels 4, 5
        data = rng.standard_normal((500, 8)).astype(np.float32) * 5.0
        data[:, 4:6] *= 3.0
        windows.append(Window(
            data=data, sampling_rate_hz=250.0,
            channel_names=tuple(f"ch{j}" for j in range(8)),
        ))
        labels.append("right")
    return windows, labels
