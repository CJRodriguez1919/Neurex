"""BrainFlow board adapter.

This module wraps BrainFlow's `BoardShim` for any of the headsets BrainFlow
supports (OpenBCI Cyton/Ganglion/Cyton+Daisy, Muse, Neurosity Crown, Emotiv
EPOC, etc.). BrainFlow is an optional dependency; install with:

    pip install "neurex[brainflow]"

or directly:

    pip install brainflow

The adapter translates BrainFlow's pull-based API ("call get_board_data()
to drain a buffer") into Neurex's push-based Sample stream so the rest of
the pipeline does not need to know which headset is connected.
"""
from __future__ import annotations

from collections.abc import Iterator

from neurex.io.board import Board, BoardInfo
from neurex.io.sample import Sample

# Mapping from human-friendly model names to BrainFlow's BoardIds enum
# values. We keep this small and curated rather than mirroring every board
# BrainFlow supports; users with exotic hardware can subclass.
_MODEL_TO_BOARD_ID = {
    "synthetic": -1,           # SYNTHETIC_BOARD
    "cyton": 0,                # CYTON_BOARD
    "ganglion": 1,             # GANGLION_BOARD
    "cyton_daisy": 2,          # CYTON_DAISY_BOARD
    "galea": 3,                # GALEA_BOARD
    "ganglion_wifi": 4,        # GANGLION_WIFI_BOARD
    "cyton_wifi": 5,           # CYTON_WIFI_BOARD
    "cyton_daisy_wifi": 6,     # CYTON_DAISY_WIFI_BOARD
    "muse_2": 22,              # MUSE_2_BOARD
    "muse_s": 39,              # MUSE_S_BOARD
    "neurosity_crown": 23,     # CROWN_BOARD
    "neurosity_notion_2": 14,  # NOTION_2_BOARD
}


class BrainFlowBoard(Board):
    """A Board backed by BrainFlow's BoardShim.

    The user is responsible for setting any required hardware-specific
    parameters via `BrainFlowInputParams`. We expose the most common ones
    as constructor kwargs and pass anything else through `extra_params`.
    """

    def __init__(
        self,
        model: str,
        serial_port: str | None = None,
        mac_address: str | None = None,
        timeout: int = 0,
        extra_params: dict | None = None,
    ):
        try:
            from brainflow.board_shim import BoardShim, BrainFlowInputParams
        except ImportError as exc:
            raise ImportError(
                "BrainFlow is not installed. Install with: pip install 'neurex[brainflow]'"
            ) from exc

        if model not in _MODEL_TO_BOARD_ID:
            raise ValueError(
                f"unknown BrainFlow model {model!r}. Supported: "
                f"{sorted(_MODEL_TO_BOARD_ID)}"
            )

        params = BrainFlowInputParams()
        if serial_port is not None:
            params.serial_port = serial_port
        if mac_address is not None:
            params.mac_address = mac_address
        if timeout:
            params.timeout = timeout
        for k, v in (extra_params or {}).items():
            setattr(params, k, v)

        self._BoardShim = BoardShim
        self._board_id = _MODEL_TO_BOARD_ID[model]
        self._shim = BoardShim(self._board_id, params)
        self._model = model
        self._info: BoardInfo | None = None

    @property
    def info(self) -> BoardInfo:
        if self._info is None:
            sr = float(self._BoardShim.get_sampling_rate(self._board_id))
            channel_names = tuple(self._BoardShim.get_eeg_names(self._board_id))
            self._info = BoardInfo(
                name=f"brainflow:{self._model}",
                sampling_rate_hz=sr,
                channel_names=channel_names,
            )
        return self._info

    def start(self) -> None:
        self._shim.prepare_session()
        self._shim.start_stream()

    def stop(self) -> None:
        try:
            self._shim.stop_stream()
        finally:
            self._shim.release_session()

    def samples(self) -> Iterator[Sample]:
        import time as _time

        eeg_channels = self._BoardShim.get_eeg_channels(self._board_id)
        sr = self.info.sampling_rate_hz
        period = 1.0 / sr
        start_time = _time.monotonic()
        sample_idx = 0
        while True:
            buf = self._shim.get_board_data()
            if buf.shape[1] == 0:
                _time.sleep(period * 8)
                continue
            for col in range(buf.shape[1]):
                channels = buf[eeg_channels, col].astype("float32")
                yield Sample(
                    timestamp_seconds=sample_idx / sr,
                    channels=channels,
                )
                sample_idx += 1
            elapsed = _time.monotonic() - start_time
            target = sample_idx * period
            if target > elapsed:
                _time.sleep(target - elapsed)
