"""Tests for the streaming pipeline."""
from __future__ import annotations

import itertools
from collections.abc import Iterator

import numpy as np
import pytest

from neurex.decoders.decoder import Decision, Decoder
from neurex.io.board import Board, BoardInfo
from neurex.io.sample import Sample, Window
from neurex.streaming.pipeline import Pipeline, PipelineConfig


class _CountingDecoder(Decoder):
    """Test decoder that records how many windows it sees."""

    def __init__(self):
        self.calls: list[Window] = []

    def fit(self, windows, labels):
        pass

    def decode(self, window: Window) -> Decision:
        self.calls.append(window)
        return Decision(label="x", confidence=1.0)


class _FiniteSyntheticBoard(Board):
    """Synthetic board that emits a fixed number of samples and stops."""

    def __init__(self, n_samples: int, sampling_rate_hz: float = 250.0, n_channels: int = 4):
        self._info = BoardInfo(
            name="finite-synthetic",
            sampling_rate_hz=sampling_rate_hz,
            channel_names=tuple(f"C{i}" for i in range(n_channels)),
        )
        self._n = n_samples
        self._n_ch = n_channels
        self._running = False

    @property
    def info(self) -> BoardInfo:
        return self._info

    def start(self) -> None:
        self._running = True

    def stop(self) -> None:
        self._running = False

    def samples(self) -> Iterator[Sample]:
        rng = np.random.default_rng(0)
        for i in range(self._n):
            if not self._running:
                return
            yield Sample(
                timestamp_seconds=i / self._info.sampling_rate_hz,
                channels=rng.standard_normal(self._n_ch).astype(np.float32),
            )


def test_pipeline_yields_decisions_at_expected_rate():
    """A 1-second window with a 0.25-second stride at 250 Hz should
    yield one decision every 62 or 63 samples after the first window
    is filled. With 1500 samples (6 seconds), expect ~20 decisions."""
    board = _FiniteSyntheticBoard(n_samples=1500)
    decoder = _CountingDecoder()
    pipeline = Pipeline(board, decoder, PipelineConfig(window_seconds=1.0, stride_seconds=0.25))

    decisions = list(pipeline.decisions())
    # We don't pin to an exact number because chunking is approximate;
    # we just make sure it's in a sensible range.
    assert 15 <= len(decisions) <= 25
    assert all(d.label == "x" for d in decisions)


def test_pipeline_passes_correct_window_size_to_decoder():
    board = _FiniteSyntheticBoard(n_samples=2000, sampling_rate_hz=500.0, n_channels=8)
    decoder = _CountingDecoder()
    pipeline = Pipeline(
        board, decoder,
        PipelineConfig(window_seconds=2.0, stride_seconds=0.5),
    )
    list(pipeline.decisions())
    assert decoder.calls, "decoder was never called"
    expected_samples = int(2.0 * 500.0)
    for w in decoder.calls:
        assert w.n_samples == expected_samples
        assert w.n_channels == 8
        assert w.sampling_rate_hz == 500.0


def test_pipeline_calls_board_start_and_stop():
    """Ensure the board lifecycle is honored even if iteration stops early."""
    board = _FiniteSyntheticBoard(n_samples=100)
    decoder = _CountingDecoder()
    pipeline = Pipeline(board, decoder)
    # Start consuming, then break early
    it = pipeline.decisions()
    try:
        next(itertools.islice(it, 0, 1), None)
    finally:
        it.close()
    # board.stop should have been called by the finally block of decisions()
    assert board._running is False


def test_pipeline_rejects_unrealistic_stride():
    board = _FiniteSyntheticBoard(n_samples=1000, sampling_rate_hz=250.0)
    decoder = _CountingDecoder()
    with pytest.raises(ValueError, match="stride_seconds"):
        Pipeline(board, decoder, PipelineConfig(window_seconds=1.0, stride_seconds=0.001))
