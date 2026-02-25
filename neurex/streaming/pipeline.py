"""Streaming pipeline: from samples to decisions in real time.

The `Pipeline` class is the orchestration layer. It takes a board, an
online filter, a window size, and a decoder, and produces a stream of
Decisions that can be consumed by an application.

Implementation notes:

  * Samples are accumulated into a ring buffer at the configured
    sampling rate. The buffer is sized as 2x the window length so that
    overlapping windows can be served without copying past data.
  * Windows are emitted on a stride. A typical setup might be a
    1-second window with a 0.25-second stride so the application sees
    a new decision four times per second.
  * The OnlineFilter is applied to incoming chunks BEFORE they are
    written to the ring buffer, so windows pulled from the buffer are
    always already filtered.
  * The pipeline is single-threaded by default. A separate thread can
    drive the board and feed samples in via `feed()`, but the decoding
    happens on whichever thread calls `decisions()`.
"""
from __future__ import annotations

import logging
from collections.abc import Iterator
from dataclasses import dataclass, field

import numpy as np

from neurex.decoders.decoder import Decision, Decoder
from neurex.io.board import Board
from neurex.io.sample import Window
from neurex.preprocess.filters import FilterSpec, OnlineFilter

log = logging.getLogger(__name__)


@dataclass(slots=True)
class PipelineConfig:
    window_seconds: float = 1.0
    stride_seconds: float = 0.25
    filter: FilterSpec = field(default_factory=FilterSpec)


class _RingBuffer:
    """Tiny append-only ring buffer for fixed-channel sample streams."""

    def __init__(self, capacity_samples: int, n_channels: int):
        self._buf = np.zeros((capacity_samples, n_channels), dtype=np.float32)
        self._capacity = capacity_samples
        self._writes = 0  # total samples ever written

    def write(self, chunk: np.ndarray) -> None:
        n = chunk.shape[0]
        if n == 0:
            return
        if n >= self._capacity:
            # If a single chunk is larger than the buffer, just keep the tail.
            self._buf[:] = chunk[-self._capacity:]
            self._writes += n
            return
        start = self._writes % self._capacity
        end = start + n
        if end <= self._capacity:
            self._buf[start:end] = chunk
        else:
            split = self._capacity - start
            self._buf[start:] = chunk[:split]
            self._buf[: end - self._capacity] = chunk[split:]
        self._writes += n

    def read_tail(self, n: int) -> np.ndarray | None:
        """Return the last n samples as a contiguous (n, n_channels) array.

        Returns None if fewer than n samples have been written so far.
        """
        if self._writes < n or n <= 0:
            return None
        end = self._writes % self._capacity
        if end == 0 and self._writes > 0:
            return self._buf[-n:].copy()
        if end >= n:
            return self._buf[end - n : end].copy()
        # wrap
        head = self._buf[self._capacity - (n - end) :]
        tail = self._buf[:end]
        return np.concatenate([head, tail], axis=0)


class Pipeline:
    """Drives a board through filtering, windowing, and a decoder."""

    def __init__(
        self,
        board: Board,
        decoder: Decoder,
        config: PipelineConfig | None = None,
    ):
        self.board = board
        self.decoder = decoder
        self.config = config or PipelineConfig()

        info = board.info
        n_ch = len(info.channel_names)
        self._window_samples = round(self.config.window_seconds * info.sampling_rate_hz)
        self._stride_samples = round(self.config.stride_seconds * info.sampling_rate_hz)
        if self._stride_samples < 1:
            raise ValueError(
                f"stride_seconds {self.config.stride_seconds} too small for sampling rate "
                f"{info.sampling_rate_hz}"
            )
        self._buffer = _RingBuffer(self._window_samples * 2, n_ch)
        self._filter = OnlineFilter(
            self.config.filter, info.sampling_rate_hz, n_ch
        )
        self._channel_names = info.channel_names
        self._sampling_rate_hz = info.sampling_rate_hz
        self._samples_since_last_decision = 0
        self._total_samples = 0

    def decisions(self) -> Iterator[Decision]:
        """Run the pipeline and yield Decisions as they are produced.

        This calls `board.start()` on entry and `board.stop()` on exit
        (via try/finally). Cancellation by raising out of the consumer
        loop will stop the board cleanly.
        """
        self.board.start()
        try:
            chunk_buf: list[np.ndarray] = []
            CHUNK = 32  # samples; flush filter every ~32 samples
            for sample in self.board.samples():
                chunk_buf.append(sample.channels)
                if len(chunk_buf) < CHUNK:
                    continue
                chunk = np.stack(chunk_buf, axis=0)
                chunk_buf.clear()
                filtered = self._filter.process(chunk)
                self._buffer.write(filtered)
                self._total_samples += filtered.shape[0]
                self._samples_since_last_decision += filtered.shape[0]

                while self._samples_since_last_decision >= self._stride_samples:
                    self._samples_since_last_decision -= self._stride_samples
                    tail = self._buffer.read_tail(self._window_samples)
                    if tail is None:
                        continue  # not enough data yet
                    window = Window(
                        data=tail,
                        sampling_rate_hz=self._sampling_rate_hz,
                        channel_names=self._channel_names,
                        start_timestamp_seconds=(
                            self._total_samples - self._window_samples
                        ) / self._sampling_rate_hz,
                    )
                    yield self.decoder.decode(window)
        finally:
            self.board.stop()
