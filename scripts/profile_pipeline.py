#!/usr/bin/env python3
"""Profile the streaming pipeline with cProfile.

Useful when you suspect a hot path is slowing things down. Outputs a
.pstats file that can be viewed with snakeviz:

    pip install snakeviz
    python scripts/profile_pipeline.py
    snakeviz pipeline.pstats
"""
from __future__ import annotations

import cProfile
import pstats

from neurex.decoders.decoder import MotorImageryDecoder
from neurex.io.board import open_board
from neurex.preprocess.filters import FilterSpec
from neurex.streaming.pipeline import Pipeline, PipelineConfig


def make_decoder() -> MotorImageryDecoder:
    """Quick-fit a decoder for profiling.

    The fitted accuracy is irrelevant here; we just need a decoder that
    accepts the synthetic board's window shape so the pipeline can run.
    """
    import numpy as np
    from neurex.io.sample import Window

    rng = np.random.default_rng(0)
    windows: list[Window] = []
    labels: list[str] = []
    for i in range(20):
        d = (rng.standard_normal((250, 8)) * 5).astype("float32")
        d[:, 2:4] *= 3.0
        windows.append(Window(data=d, sampling_rate_hz=250.0,
                              channel_names=tuple(f"ch{j}" for j in range(8))))
        labels.append("left")
        d = (rng.standard_normal((250, 8)) * 5).astype("float32")
        d[:, 4:6] *= 3.0
        windows.append(Window(data=d, sampling_rate_hz=250.0,
                              channel_names=tuple(f"ch{j}" for j in range(8))))
        labels.append("right")
    decoder = MotorImageryDecoder()
    decoder.fit(windows, labels)
    return decoder


def run_pipeline(n_decisions: int = 50) -> None:
    board = open_board("synthetic")
    decoder = make_decoder()
    config = PipelineConfig(
        window_seconds=1.0,
        stride_seconds=0.25,
        filter=FilterSpec(bandpass=(8.0, 30.0), notch_hz=50.0),
    )
    pipeline = Pipeline(board=board, decoder=decoder, config=config)
    seen = 0
    for _ in pipeline.decisions():
        seen += 1
        if seen >= n_decisions:
            break


def main() -> None:
    profiler = cProfile.Profile()
    profiler.enable()
    run_pipeline()
    profiler.disable()

    profiler.dump_stats("pipeline.pstats")
    stats = pstats.Stats(profiler).sort_stats("cumulative")
    stats.print_stats(30)
    print()
    print("wrote pipeline.pstats; visualize with: snakeviz pipeline.pstats")


if __name__ == "__main__":
    main()
