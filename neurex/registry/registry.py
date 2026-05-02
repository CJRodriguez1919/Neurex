"""Model registry: save and load fitted decoders.

Once a decoder is calibrated for a subject, it should not have to be
re-fitted every session. The registry persists fitted decoders to disk
along with provenance metadata (when, on what hardware, with which
session, against which version of Neurex).

We use joblib for the actual serialization, which handles NumPy arrays
and scikit-learn objects efficiently. Metadata is in YAML alongside the
model file. The intent is that the registry directory can be checked
into a private git repo (don't commit subject EEG data, but the trained
model itself is usually fine), and that future sessions can locate the
right model by subject + paradigm.

Layout on disk:

    registry_root/
      <subject_id>/
        <paradigm>/
          <model_id>/
            model.joblib       <- the pickled decoder
            meta.yaml          <- provenance metadata
            metrics.yaml       <- training/validation metrics

A model_id is a short hash of the calibration session that produced it.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from datetime import UTC
from pathlib import Path
from typing import Any

import yaml

from neurex._version import __version__
from neurex.decoders.decoder import Decoder


@dataclass(slots=True)
class ModelMetadata:
    subject_id: str
    paradigm: str
    decoder_class: str
    """Fully-qualified class name, e.g., 'neurex.decoders.decoder.MotorImageryDecoder'"""

    neurex_version: str
    """Version of Neurex used to fit the model. Important for forward-compat."""

    fitted_at: str
    """ISO 8601 UTC timestamp"""

    session_dir: str
    """Path of the calibration session that produced this model"""

    sampling_rate_hz: float
    channel_names: list[str]
    n_training_trials: int
    label_counts: dict[str, int]
    notes: str = ""
    extras: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ModelMetadata:
        return cls(**d)


@dataclass(slots=True)
class ModelMetrics:
    accuracy: float = 0.0
    """Cross-validated accuracy on the training session"""

    confusion_matrix: list[list[int]] = field(default_factory=list)
    classes: list[str] = field(default_factory=list)
    extras: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ModelMetrics:
        return cls(
            accuracy=float(d.get("accuracy", 0.0)),
            confusion_matrix=d.get("confusion_matrix", []),
            classes=d.get("classes", []),
            extras=d.get("extras", {}),
        )


def _hash_session_dir(path: str | Path) -> str:
    """Short stable hash of a calibration session directory.

    Used as model_id. We hash the metadata file and the trial file
    listing, not the trial contents themselves, because rehashing
    100 MB of EEG on every model save is wasteful. The probability of
    collision is negligible at our scale.
    """
    p = Path(path)
    h = hashlib.sha256()
    meta_file = p / "metadata.yaml"
    if meta_file.exists():
        h.update(meta_file.read_bytes())
    for trial_file in sorted(p.glob("trial_*.npz")):
        h.update(trial_file.name.encode())
        # Just file size, not contents. Good enough for an ID.
        h.update(str(trial_file.stat().st_size).encode())
    return h.hexdigest()[:12]


class ModelRegistry:
    """File-system-backed registry for fitted decoders."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def save(
        self,
        decoder: Decoder,
        metadata: ModelMetadata,
        metrics: ModelMetrics | None = None,
        model_id: str | None = None,
    ) -> Path:
        """Persist a fitted decoder. Returns the model directory path."""
        try:
            import joblib
        except ImportError as exc:
            raise ImportError(
                "joblib is required for model persistence. Install with: "
                "pip install joblib"
            ) from exc

        if model_id is None:
            model_id = _hash_session_dir(metadata.session_dir)

        target = self.root / metadata.subject_id / metadata.paradigm / model_id
        target.mkdir(parents=True, exist_ok=True)

        joblib.dump(decoder, target / "model.joblib", compress=3)
        with open(target / "meta.yaml", "w") as f:
            yaml.safe_dump(metadata.to_dict(), f, sort_keys=False)
        if metrics is not None:
            with open(target / "metrics.yaml", "w") as f:
                yaml.safe_dump(metrics.to_dict(), f, sort_keys=False)

        # Also write a JSON pointer at the paradigm level pointing to the
        # latest model_id for this subject+paradigm. This is a convenience
        # for "load latest" calls.
        latest_pointer = self.root / metadata.subject_id / metadata.paradigm / "latest.json"
        with open(latest_pointer, "w") as f:
            json.dump({"model_id": model_id}, f, indent=2)

        return target

    def load(self, subject_id: str, paradigm: str, model_id: str | None = None) -> Decoder:
        """Load a fitted decoder. If model_id is None, load latest."""
        try:
            import joblib
        except ImportError as exc:
            raise ImportError(
                "joblib is required for model persistence. Install with: "
                "pip install joblib"
            ) from exc

        if model_id is None:
            pointer = self.root / subject_id / paradigm / "latest.json"
            if not pointer.exists():
                raise FileNotFoundError(
                    f"no latest model for subject={subject_id} paradigm={paradigm} "
                    f"in {self.root}"
                )
            with open(pointer) as f:
                model_id = json.load(f)["model_id"]

        target = self.root / subject_id / paradigm / model_id / "model.joblib"
        if not target.exists():
            raise FileNotFoundError(f"model file not found: {target}")
        return joblib.load(target)

    def list_models(self, subject_id: str | None = None) -> list[ModelMetadata]:
        """List all models, optionally filtered by subject."""
        results: list[ModelMetadata] = []
        if subject_id is not None:
            subject_dirs = [self.root / subject_id] if (self.root / subject_id).is_dir() else []
        else:
            subject_dirs = [d for d in self.root.iterdir() if d.is_dir()]

        for sd in subject_dirs:
            for paradigm_dir in sd.iterdir():
                if not paradigm_dir.is_dir():
                    continue
                for model_dir in paradigm_dir.iterdir():
                    meta_file = model_dir / "meta.yaml"
                    if not meta_file.exists():
                        continue
                    with open(meta_file) as f:
                        results.append(ModelMetadata.from_dict(yaml.safe_load(f)))
        return results


def make_metadata_from_session(
    session_dir: str | Path,
    decoder: Decoder,
    notes: str = "",
) -> ModelMetadata:
    """Build a ModelMetadata from a saved calibration session.

    Convenience helper for the typical case where we just trained a
    decoder on a session and want to register it with sane defaults.
    """
    from datetime import datetime

    from neurex.calibration.session import CalibrationSession

    session = CalibrationSession.load(session_dir)
    decoder_class = f"{type(decoder).__module__}.{type(decoder).__name__}"

    return ModelMetadata(
        subject_id=session.metadata.subject_id,
        paradigm=session.metadata.paradigm,
        decoder_class=decoder_class,
        neurex_version=__version__,
        fitted_at=datetime.now(UTC).isoformat(timespec="seconds"),
        session_dir=str(Path(session_dir).resolve()),
        sampling_rate_hz=session.metadata.sampling_rate_hz,
        channel_names=list(session.metadata.channel_names),
        n_training_trials=len(session.trials),
        label_counts=session.label_counts(),
        notes=notes,
    )
