"""Benchmarks for end-to-end decoder transform/decode.

These exercise the path that runs in production: take a fitted decoder,
hand it a single window, get a Decision back. The latency reported here
is the per-decision compute time of the decoder; it does not include
filter or window-assembly time (those are separately benchmarked).
"""
from __future__ import annotations

from neurex.decoders.decoder import MotorImageryDecoder
from neurex.decoders.ssvep import SSVEPDecoder


def test_motor_imagery_decode(benchmark, short_window, motor_imagery_training_set):
    windows, labels = motor_imagery_training_set
    decoder = MotorImageryDecoder()
    decoder.fit(windows, labels)
    benchmark(decoder.decode, short_window)


def test_ssvep_decode(benchmark, long_window):
    decoder = SSVEPDecoder(frequencies_hz=[8.0, 10.0, 12.0, 15.0], n_harmonics=2)
    benchmark(decoder.decode, long_window)
