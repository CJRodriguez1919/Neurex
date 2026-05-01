"""Tests for calibration session machinery."""
from __future__ import annotations

from collections import Counter

import numpy as np
import pytest

from neurex.calibration.session import (
    CalibrationSession,
    SessionMetadata,
    Trial,
    randomize_cue_sequence,
)


def _make_metadata(**overrides) -> SessionMetadata:
    base = {
        "subject_id": "test_subject",
        "session_id": "abc123",
        "paradigm": "motor_imagery_2class",
        "board_name": "synthetic",
        "sampling_rate_hz": 250.0,
        "channel_names": ("Fp1", "Fp2", "C3", "C4"),
        "notes": "",
        "timestamp": "2026-04-01T12:00:00",
        "neurex_version": "0.6.2",
    }
    base.update(overrides)
    return SessionMetadata(**base)


def _make_trial(label: str, seed: int) -> Trial:
    rng = np.random.default_rng(seed)
    return Trial(
        label=label,
        cue_onset_seconds=float(seed) * 4.0,
        duration_seconds=2.0,
        data=rng.standard_normal((500, 4)).astype(np.float32),
        sampling_rate_hz=250.0,
        channel_names=("Fp1", "Fp2", "C3", "C4"),
    )


class TestCalibrationSession:
    def test_label_counts(self):
        session = CalibrationSession(metadata=_make_metadata())
        for i in range(5):
            session.add_trial(_make_trial("left", seed=i))
        for i in range(7):
            session.add_trial(_make_trial("right", seed=100 + i))
        counts = session.label_counts()
        assert counts == {"left": 5, "right": 7}

    def test_to_windows(self):
        session = CalibrationSession(metadata=_make_metadata())
        session.add_trial(_make_trial("left", seed=0))
        windows = session.windows()
        assert len(windows) == 1
        assert windows[0].n_samples == 500
        assert windows[0].n_channels == 4

    def test_save_and_load_roundtrip(self, tmp_path):
        session = CalibrationSession(metadata=_make_metadata())
        for i in range(3):
            session.add_trial(_make_trial("left", seed=i))
            session.add_trial(_make_trial("right", seed=100 + i))

        target = tmp_path / "session_a"
        session.save(target)

        loaded = CalibrationSession.load(target)
        assert loaded.metadata.subject_id == session.metadata.subject_id
        assert loaded.metadata.paradigm == session.metadata.paradigm
        assert len(loaded.trials) == 6
        assert loaded.label_counts() == session.label_counts()
        # Check that one trial's data round-trips exactly
        np.testing.assert_array_equal(loaded.trials[0].data, session.trials[0].data)

    def test_save_refuses_to_overwrite(self, tmp_path):
        session = CalibrationSession(metadata=_make_metadata())
        session.add_trial(_make_trial("left", seed=0))
        target = tmp_path / "session_b"
        session.save(target)
        # Saving to the same target should refuse
        with pytest.raises(FileExistsError, match="already contains"):
            session.save(target)

    def test_load_missing_directory(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            CalibrationSession.load(tmp_path / "does_not_exist")

    def test_load_directory_with_no_trials(self, tmp_path):
        target = tmp_path / "empty_session"
        target.mkdir()
        # Write metadata but no trial files
        with open(target / "metadata.yaml", "w") as f:
            import yaml
            yaml.safe_dump(_make_metadata().to_dict(), f)
        with pytest.raises(ValueError, match="no trial files"):
            CalibrationSession.load(target)


class TestRandomizeCueSequence:
    def test_correct_count_per_label(self):
        seq = randomize_cue_sequence(["left", "right"], n_per_label=10, seed=42)
        counts = Counter(seq)
        assert counts == {"left": 10, "right": 10}
        assert len(seq) == 20

    def test_max_consecutive_respected(self):
        seq = randomize_cue_sequence(
            ["left", "right"], n_per_label=20, seed=7, max_consecutive=3
        )
        # Find the longest run
        longest = 1
        current = 1
        for i in range(1, len(seq)):
            if seq[i] == seq[i - 1]:
                current += 1
                longest = max(longest, current)
            else:
                current = 1
        assert longest <= 3

    def test_rejects_invalid_n_per_label(self):
        with pytest.raises(ValueError, match=">= 1"):
            randomize_cue_sequence(["a", "b"], n_per_label=0)

    def test_rejects_invalid_max_consecutive(self):
        with pytest.raises(ValueError, match=">= 1"):
            randomize_cue_sequence(["a", "b"], n_per_label=5, max_consecutive=0)

    def test_seeded_reproducibility(self):
        s1 = randomize_cue_sequence(["a", "b", "c"], n_per_label=5, seed=11)
        s2 = randomize_cue_sequence(["a", "b", "c"], n_per_label=5, seed=11)
        assert s1 == s2
