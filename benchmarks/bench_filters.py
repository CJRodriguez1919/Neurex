"""Benchmarks for the streaming filter pipeline.

Targets:
  * `filter_window`: offline filtfilt on a 1-second window. Should be
    <1ms on commodity hardware for 8-channel input.
  * `OnlineFilter.process`: stateful causal filter on a 32-sample chunk.
    Should be <0.2ms for 8-channel input.

If these regress significantly, real-time pipelines start missing
their stride deadlines on slower devices (Raspberry Pi 4, mid-range
laptops).
"""
from __future__ import annotations

import pytest

from neurex.preprocess.filters import FilterSpec, OnlineFilter, filter_window


SPEC = FilterSpec(bandpass=(8.0, 30.0), notch_hz=50.0)


def test_filter_window_short(benchmark, short_window):
    benchmark(filter_window, short_window, SPEC)


def test_filter_window_long(benchmark, long_window):
    benchmark(filter_window, long_window, SPEC)


def test_online_filter_chunk(benchmark, short_window):
    f = OnlineFilter(SPEC, sampling_rate_hz=short_window.sampling_rate_hz,
                     n_channels=short_window.n_channels)
    chunk = short_window.data[:32]

    def step():
        return f.process(chunk)

    benchmark(step)
