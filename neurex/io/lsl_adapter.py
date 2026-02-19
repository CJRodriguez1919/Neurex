"""Lab Streaming Layer (LSL) board adapter.

LSL is a research-grade transport for time-aligned streams. Many academic
EEG rigs publish over LSL; this adapter consumes any LSL outlet whose type
is "EEG".

Optional dependency. Install with:

    pip install "neurex[lsl]"
"""
from __future__ import annotations

from collections.abc import Iterator

from neurex.io.board import Board, BoardInfo
from neurex.io.sample import Sample


class LSLBoard(Board):
    def __init__(self, stream_name: str | None = None, timeout_seconds: float = 10.0):
        try:
            from pylsl import StreamInlet, resolve_byprop, resolve_streams
        except ImportError as exc:
            raise ImportError(
                "pylsl is not installed. Install with: pip install 'neurex[lsl]'"
            ) from exc

        self._StreamInlet = StreamInlet
        self._stream_name = stream_name
        self._timeout = timeout_seconds
        if stream_name is not None:
            streams = resolve_byprop("name", stream_name, timeout=timeout_seconds)
        else:
            streams = [s for s in resolve_streams(wait_time=timeout_seconds) if s.type() == "EEG"]
        if not streams:
            raise RuntimeError(f"no LSL EEG stream found (looking for {stream_name or 'any EEG'})")
        self._stream_info = streams[0]
        self._inlet: StreamInlet | None = None

        sr = float(self._stream_info.nominal_srate())
        # Channel names are stored in the stream's XML description; fall
        # back to indexed names if they are missing.
        ch_count = self._stream_info.channel_count()
        try:
            ch = []
            cur = self._stream_info.desc().child("channels").child("channel")
            for _ in range(ch_count):
                ch.append(cur.child_value("label") or f"ch{len(ch)}")
                cur = cur.next_sibling()
            channel_names = tuple(ch)
        except Exception:
            channel_names = tuple(f"ch{i}" for i in range(ch_count))

        self._info = BoardInfo(
            name=f"lsl:{self._stream_info.name()}",
            sampling_rate_hz=sr,
            channel_names=channel_names,
        )

    @property
    def info(self) -> BoardInfo:
        return self._info

    def start(self) -> None:
        self._inlet = self._StreamInlet(self._stream_info)

    def stop(self) -> None:
        self._inlet = None  # GC handles the rest

    def samples(self) -> Iterator[Sample]:
        if self._inlet is None:
            raise RuntimeError("LSLBoard not started")
        import numpy as _np
        sample_idx = 0
        sr = self._info.sampling_rate_hz
        while True:
            sample, _timestamp = self._inlet.pull_sample(timeout=1.0)
            if sample is None:
                continue
            yield Sample(
                timestamp_seconds=sample_idx / sr,
                channels=_np.asarray(sample, dtype=_np.float32),
            )
            sample_idx += 1
