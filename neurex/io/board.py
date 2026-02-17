"""Board adapters: the boundary between physical hardware and Neurex.

A `Board` is the abstract interface for any source of EEG data. Concrete
implementations include:

  * `BrainFlowBoard`    - any board supported by the BrainFlow library
                          (OpenBCI Cyton, Ganglion, Muse, Crown, ...)
  * `LSLBoard`          - any device exposing a Lab Streaming Layer outlet
  * `ReplayBoard`       - replays a previously recorded session at original
                          sampling rate; used for tests and offline tuning
  * `SyntheticBoard`    - generates plausible EEG-shaped noise + planted
                          features; used in CI and for development without
                          hardware

The interface is deliberately small. A board has a sampling rate, a set
of channel names, and a way to start, read samples, and stop. Anything
else (gain, impedance, hardware-specific configuration) is set at
construction time and not part of the abstract interface.

Users typically do not instantiate a Board directly. Use `open_board()`
in this module, which dispatches based on a string identifier so the
same application code can run against real hardware in production and a
SyntheticBoard in tests.
"""
from __future__ import annotations

import abc
from collections.abc import Iterator
from dataclasses import dataclass

from neurex.io.sample import Sample


@dataclass(frozen=True, slots=True)
class BoardInfo:
    """Static metadata about a physical (or virtual) headset."""

    name: str
    sampling_rate_hz: float
    channel_names: tuple[str, ...]
    notch_frequency_hz: float = 50.0
    """Mains hum frequency. 50 Hz in EU/UK/AU/most of Asia, 60 Hz in NA/parts of SA/JP."""


class Board(abc.ABC):
    """Abstract source of EEG samples."""

    @property
    @abc.abstractmethod
    def info(self) -> BoardInfo: ...

    @abc.abstractmethod
    def start(self) -> None:
        """Begin sampling. After this returns, calls to `samples()` will yield."""

    @abc.abstractmethod
    def stop(self) -> None:
        """Stop sampling and release hardware. After this, the board may be discarded."""

    @abc.abstractmethod
    def samples(self) -> Iterator[Sample]:
        """Yield samples as they arrive.

        This is a blocking iterator. It returns one Sample per electrode
        sampling event. The exact pacing depends on the underlying
        device, but in practice samples will arrive in small bursts
        because most boards transmit packets of multiple samples at
        once. The iterator hides this batching from the caller.
        """


def open_board(spec: str, **kwargs) -> Board:
    """Open a board by string identifier.

    Examples:
        >>> open_board("synthetic")
        >>> open_board("brainflow:cyton", serial_port="/dev/ttyUSB0")
        >>> open_board("lsl", stream_name="OpenBCI_EEG")
        >>> open_board("replay", path="recording.npz")

    Implementations are imported lazily so the BrainFlow / pylsl
    dependencies are only required when the corresponding board type is
    actually used.
    """
    head, _, tail = spec.partition(":")
    head = head.lower()

    if head == "synthetic":
        from neurex.io.synthetic import SyntheticBoard
        return SyntheticBoard(**kwargs)

    if head == "replay":
        from neurex.io.replay import ReplayBoard
        return ReplayBoard(**kwargs)

    if head == "brainflow":
        from neurex.io.brainflow_adapter import BrainFlowBoard
        return BrainFlowBoard(model=tail, **kwargs)

    if head == "lsl":
        from neurex.io.lsl_adapter import LSLBoard
        return LSLBoard(**kwargs)

    raise ValueError(
        f"unknown board spec {spec!r}. "
        f"Expected one of: synthetic, replay, brainflow:<model>, lsl"
    )
