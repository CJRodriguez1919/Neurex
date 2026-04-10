"""End-to-end motor imagery example.

This script demonstrates the full Neurex pipeline:

  1. Capture a small calibration set on the synthetic board (or replace
     with a real board in the open_board() call below).
  2. Train a MotorImageryDecoder on the calibration data.
  3. Run real-time decoding for a fixed duration and print decisions
     as they arrive.

To run this with a real OpenBCI Cyton on Linux:

    pip install "neurex[brainflow]"
    python examples/motor_imagery.py --board "brainflow:cyton" --serial-port /dev/ttyUSB0

Run it with the synthetic board (the default):

    python examples/motor_imagery.py
"""
from __future__ import annotations

import argparse
import time

from neurex.decoders.decoder import MotorImageryDecoder
from neurex.io.board import open_board
from neurex.io.sample import Window
from neurex.preprocess.filters import FilterSpec, common_average_reference, filter_window
from neurex.streaming.pipeline import Pipeline, PipelineConfig


def collect_calibration_windows(board, n_per_class: int, window_seconds: float):
    """Stub: in real use, prompt the user to perform left- and right-hand imagery
    while recording. Here we synthesize windows for demonstration."""
    import numpy as np
    rng = np.random.default_rng(0)
    sr = board.info.sampling_rate_hz
    n_samples = int(round(window_seconds * sr))
    n_channels = len(board.info.channel_names)
    windows: list[Window] = []
    labels: list[str] = []
    for cls in (0, 1):
        for _ in range(n_per_class):
            data = rng.standard_normal((n_samples, n_channels)).astype("float32") * 4.0
            half = n_channels // 2
            if cls == 0:
                data[:, :half] *= 0.3
            else:
                data[:, half:] *= 0.3
            w = Window(
                data=data,
                sampling_rate_hz=sr,
                channel_names=board.info.channel_names,
            )
            spec = FilterSpec(bandpass=(8.0, 30.0), notch_hz=50.0)
            w = filter_window(w, spec)
            w = common_average_reference(w)
            windows.append(w)
            labels.append("left" if cls == 0 else "right")
    return windows, labels


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--board", default="synthetic")
    parser.add_argument("--serial-port", default=None)
    parser.add_argument("--seconds", type=float, default=10.0)
    args = parser.parse_args()

    board_kwargs = {}
    if args.serial_port:
        board_kwargs["serial_port"] = args.serial_port
    board = open_board(args.board, **board_kwargs)

    print(f"connected to {board.info.name} @ {board.info.sampling_rate_hz} Hz")
    print(f"channels: {', '.join(board.info.channel_names)}")
    print()
    print("collecting synthetic calibration windows...")
    windows, labels = collect_calibration_windows(board, n_per_class=30, window_seconds=2.0)
    decoder = MotorImageryDecoder(n_csp_components=4)
    decoder.fit(windows, labels)
    print(f"decoder fitted on {len(windows)} windows.")
    print()
    print(f"starting real-time decoding for {args.seconds:.1f} seconds...")

    config = PipelineConfig(
        window_seconds=2.0,
        stride_seconds=0.5,
        filter=FilterSpec(bandpass=(8.0, 30.0), notch_hz=50.0),
    )
    pipeline = Pipeline(board, decoder, config)

    start = time.monotonic()
    for decision in pipeline.decisions():
        elapsed = time.monotonic() - start
        if elapsed > args.seconds:
            break
        print(f"  t={elapsed:5.1f}s  label={decision.label:6}  conf={decision.confidence:.2f}")


if __name__ == "__main__":
    main()
