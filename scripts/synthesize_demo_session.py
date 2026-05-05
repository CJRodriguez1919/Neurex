#!/usr/bin/env python3
"""Generate a synthetic calibration session for demos and tests.

Produces a complete CalibrationSession on disk that can be loaded by
the registry, fed to a decoder, and used in notebooks. Saves to
./demo_session/ by default.

Usage:
    python scripts/synthesize_demo_session.py [--output PATH] [--n-trials N]
"""
from __future__ import annotations

import argparse
import datetime as _dt
from pathlib import Path

import numpy as np

from neurex import __version__
from neurex.calibration.session import (
    CalibrationSession,
    SessionMetadata,
    Trial,
    randomize_cue_sequence,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("demo_session"))
    parser.add_argument("--n-trials", type=int, default=20,
                        help="trials per class (total = 2 * n_trials)")
    parser.add_argument("--sampling-rate", type=float, default=250.0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    n_channels = 8
    duration = 2.0
    n_samples = int(round(duration * args.sampling_rate))
    channel_names = ("Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4")

    metadata = SessionMetadata(
        subject_id="demo_subject",
        session_id=_dt.datetime.now().strftime("%Y%m%d_%H%M%S"),
        paradigm="motor_imagery_2class",
        board_name="synthetic",
        sampling_rate_hz=args.sampling_rate,
        channel_names=channel_names,
        notes="auto-generated demo session",
        timestamp=_dt.datetime.now().isoformat(timespec="seconds"),
        neurex_version=__version__,
    )
    session = CalibrationSession(metadata=metadata)

    cue_sequence = randomize_cue_sequence(["left", "right"], n_per_label=args.n_trials, seed=args.seed)
    cue_onset = 1.0
    iti = 1.5  # inter-trial interval

    for label in cue_sequence:
        data = (rng.standard_normal((n_samples, n_channels)) * 5.0).astype(np.float32)
        # Plant class-specific patterns: 'left' has more variance on C3 (idx 4),
        # 'right' on C4 (idx 5). Standard motor cortex lateralization.
        if label == "left":
            data[:, 4] *= 3.0
        else:
            data[:, 5] *= 3.0
        session.add_trial(Trial(
            label=label,
            cue_onset_seconds=cue_onset,
            duration_seconds=duration,
            data=data,
            sampling_rate_hz=args.sampling_rate,
            channel_names=channel_names,
        ))
        cue_onset += duration + iti

    if args.output.exists():
        print(f"output path {args.output} already exists; remove it first")
        raise SystemExit(2)

    target = session.save(args.output)
    print(f"wrote {len(session.trials)} trials to {target}")
    print(f"label counts: {session.label_counts()}")


if __name__ == "__main__":
    main()
