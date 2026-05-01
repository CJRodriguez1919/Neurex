"""Calibration session orchestration.

A "calibration session" is a sequence of trials in which the user is
prompted to perform specific mental tasks (or attend to specific
stimuli) while EEG is recorded. The output is a labeled dataset suitable
for training a decoder.

This module owns the session-level concerns:

  * Trial scheduling (how long each cue lasts, ITI between trials,
    randomization across conditions)
  * Marker injection (so downstream analysis knows when each cue began)
  * On-disk persistence (Calibration sessions can be re-loaded for
    re-fitting later, replaying with different parameters, or sharing
    with collaborators)

It is deliberately decoupled from any specific UI. A console UI, a
PsychoPy script, a JS browser app, or a headless test all use the same
`Session` API. The thing that draws the cues to the user lives outside.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

from neurex.io.sample import Window


@dataclass(slots=True, frozen=True)
class Trial:
    """A single calibration trial: one cue, one labeled segment of EEG."""

    label: str
    cue_onset_seconds: float
    """Time in seconds, relative to session start, when the cue appeared."""

    duration_seconds: float
    """How long the user was expected to perform the task."""

    data: np.ndarray
    """Trial EEG, shape (n_samples, n_channels), float32."""

    sampling_rate_hz: float
    channel_names: tuple[str, ...]

    def to_window(self) -> Window:
        return Window(
            data=self.data,
            sampling_rate_hz=self.sampling_rate_hz,
            channel_names=self.channel_names,
            start_timestamp_seconds=self.cue_onset_seconds,
        )


@dataclass(slots=True)
class SessionMetadata:
    """Static metadata recorded with each calibration session."""

    subject_id: str
    """Pseudonymous identifier. Real names are NOT logged here."""

    session_id: str
    paradigm: str
    """e.g., 'motor_imagery_2class', 'p300_speller', 'ssvep_4target'"""

    board_name: str
    sampling_rate_hz: float
    channel_names: tuple[str, ...]
    notes: str = ""
    timestamp: str = ""
    neurex_version: str = ""

    def to_dict(self) -> dict:
        return {
            "subject_id": self.subject_id,
            "session_id": self.session_id,
            "paradigm": self.paradigm,
            "board_name": self.board_name,
            "sampling_rate_hz": self.sampling_rate_hz,
            "channel_names": list(self.channel_names),
            "notes": self.notes,
            "timestamp": self.timestamp,
            "neurex_version": self.neurex_version,
        }

    @classmethod
    def from_dict(cls, d: dict) -> SessionMetadata:
        return cls(
            subject_id=d["subject_id"],
            session_id=d["session_id"],
            paradigm=d["paradigm"],
            board_name=d["board_name"],
            sampling_rate_hz=float(d["sampling_rate_hz"]),
            channel_names=tuple(d["channel_names"]),
            notes=d.get("notes", ""),
            timestamp=d.get("timestamp", ""),
            neurex_version=d.get("neurex_version", ""),
        )


@dataclass(slots=True)
class CalibrationSession:
    """A complete calibration session: metadata + trials.

    Sessions are persisted as a directory containing `metadata.yaml`
    and one `trial_NNN.npz` per trial. We picked NPZ for the trial
    payload because it is the standard NumPy serialization format and
    we did not want a hard pandas dependency in the calibration module.
    """
    metadata: SessionMetadata
    trials: list[Trial] = field(default_factory=list)

    def add_trial(self, trial: Trial) -> None:
        self.trials.append(trial)

    def labels(self) -> list[str]:
        return [t.label for t in self.trials]

    def windows(self) -> list[Window]:
        return [t.to_window() for t in self.trials]

    def label_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for t in self.trials:
            counts[t.label] = counts.get(t.label, 0) + 1
        return counts

    def save(self, directory: str | Path) -> Path:
        """Save the session to a directory.

        The directory is created if it does not exist. If it already
        contains files matching the trial naming pattern, this raises
        rather than silently overwriting; clear the directory first.
        """
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)

        existing_trials = list(d.glob("trial_*.npz"))
        if existing_trials:
            raise FileExistsError(
                f"directory {d} already contains {len(existing_trials)} trial files; "
                f"refusing to overwrite. Clear the directory first."
            )

        with open(d / "metadata.yaml", "w") as f:
            yaml.safe_dump(self.metadata.to_dict(), f, sort_keys=False)

        for i, trial in enumerate(self.trials):
            np.savez_compressed(
                d / f"trial_{i:04d}.npz",
                label=trial.label,
                cue_onset_seconds=trial.cue_onset_seconds,
                duration_seconds=trial.duration_seconds,
                data=trial.data,
                sampling_rate_hz=trial.sampling_rate_hz,
                channel_names=np.array(list(trial.channel_names), dtype=object),
            )

        # Also write a small JSON summary for quick inspection
        summary = {
            "n_trials": len(self.trials),
            "label_counts": self.label_counts(),
            "metadata": self.metadata.to_dict(),
        }
        with open(d / "summary.json", "w") as f:
            json.dump(summary, f, indent=2)

        return d

    @classmethod
    def load(cls, directory: str | Path) -> CalibrationSession:
        d = Path(directory)
        if not d.is_dir():
            raise FileNotFoundError(f"calibration session directory not found: {d}")

        with open(d / "metadata.yaml") as f:
            meta = SessionMetadata.from_dict(yaml.safe_load(f))

        trial_files = sorted(d.glob("trial_*.npz"))
        if not trial_files:
            raise ValueError(f"no trial files found in {d}")

        trials: list[Trial] = []
        for tf in trial_files:
            archive = np.load(tf, allow_pickle=True)
            trials.append(
                Trial(
                    label=str(archive["label"]),
                    cue_onset_seconds=float(archive["cue_onset_seconds"]),
                    duration_seconds=float(archive["duration_seconds"]),
                    data=archive["data"].astype(np.float32),
                    sampling_rate_hz=float(archive["sampling_rate_hz"]),
                    channel_names=tuple(str(x) for x in archive["channel_names"]),
                )
            )

        return cls(metadata=meta, trials=trials)


def randomize_cue_sequence(
    labels: list[str],
    n_per_label: int,
    seed: int | None = None,
    max_consecutive: int = 3,
) -> list[str]:
    """Generate a randomized cue sequence with a no-runs constraint.

    Returns a sequence of length len(labels) * n_per_label, each label
    appearing exactly n_per_label times, randomized but with at most
    `max_consecutive` repeats of the same label in a row.

    Why the constraint: for motor imagery, three consecutive "left hand"
    cues induces an attentional pattern in the user that biases the
    recording. We avoid this by rejecting any random ordering with too
    many runs and resampling.
    """
    rng = np.random.default_rng(seed)
    if n_per_label < 1:
        raise ValueError(f"n_per_label must be >= 1, got {n_per_label}")
    if max_consecutive < 1:
        raise ValueError(f"max_consecutive must be >= 1, got {max_consecutive}")

    sequence = list(np.repeat(labels, n_per_label))
    for _attempt in range(100):
        rng.shuffle(sequence)
        if _max_run(sequence) <= max_consecutive:
            return sequence
    # If we cannot satisfy the constraint, fall back to interleaving and
    # warn. This happens with very small n_per_label.
    return _interleave(labels, n_per_label)


def _max_run(seq: list[str]) -> int:
    if not seq:
        return 0
    longest = current = 1
    for i in range(1, len(seq)):
        if seq[i] == seq[i - 1]:
            current += 1
            longest = max(longest, current)
        else:
            current = 1
    return longest


def _interleave(labels: list[str], n_per_label: int) -> list[str]:
    out: list[str] = []
    for _ in range(n_per_label):
        out.extend(labels)
    return out
