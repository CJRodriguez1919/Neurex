"""ReplayBoard: replay a previously recorded session."""
from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from neurex.io.board import Board, BoardInfo
from neurex.io.sample import Sample


class ReplayBoard(Board):
    """Replay a session captured with `neurex record`.

    Recording format is a single .npz with:
      - data: (n_samples, n_channels) float32
      - sampling_rate_hz: () float64
      - channel_names: (n_channels,) array of strings
      - markers: (n_markers, 2) int (sample_index, marker_value), optional
    """

    def __init__(self, path: str, realtime: bool = True):
        archive = np.load(path, allow_pickle=False)
        self._data = archive["data"].astype(np.float32)
        sr = float(archive["sampling_rate_hz"])
        channel_names = tuple(str(x) for x in archive["channel_names"])
        self._info = BoardInfo(name=f"replay:{path}", sampling_rate_hz=sr, channel_names=channel_names)
        self._realtime = realtime
        self._running = False

    @property
    def info(self) -> BoardInfo:
        return self._info

    def start(self) -> None:
        self._running = True

    def stop(self) -> None:
        self._running = False

    def samples(self) -> Iterator[Sample]:
        import time as _time
        sr = self._info.sampling_rate_hz
        period = 1.0 / sr
        t0 = _time.monotonic()
        for i in range(self._data.shape[0]):
            if not self._running:
                return
            yield Sample(
                timestamp_seconds=i / sr,
                channels=self._data[i].copy(),
            )
            if self._realtime:
                target = t0 + (i + 1) * period
                slack = target - _time.monotonic()
                if slack > 0:
                    _time.sleep(slack)
