"""Decoders: turn features into intent.

A decoder is the last mile of the BCI pipeline. It takes a feature
vector (or a Window, depending on the decoder family) and returns a
prediction. Predictions are not arrays of probabilities; they are
typed `Decision` objects that carry the predicted label, the
confidence, and a small dictionary of explanatory data that an
application can render to the user.

The contract:

  decoder = SomeDecoder(...)
  decoder.fit(training_windows, training_labels)
  decision = decoder.decode(window)

Every decoder is fittable, picklable (via `joblib`), and stateless
during `decode` calls (no hidden filter state). State that needs to
persist (filter taps, calibration baselines) lives in the calibration
module.
"""
from __future__ import annotations

import abc
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import StandardScaler

from neurex.features.spectral import (
    CSPFilters,
    apply_csp,
    band_powers,
    fit_csp,
)
from neurex.io.sample import Window


@dataclass(slots=True)
class Decision:
    """The result of running a decoder on a single window."""

    label: str
    confidence: float
    """Confidence score in [0, 1]. Decoder-specific interpretation."""

    extras: dict[str, Any] = field(default_factory=dict)
    """Decoder-specific additional fields. Always optional to read."""


class Decoder(abc.ABC):
    """Abstract decoder. Concrete subclasses implement fit + decode."""

    @abc.abstractmethod
    def fit(self, windows: list[Window], labels: list[str]) -> None: ...

    @abc.abstractmethod
    def decode(self, window: Window) -> Decision: ...


class MotorImageryDecoder(Decoder):
    """Two-class motor imagery decoder.

    Classifies windows as one of two motor imagery conditions, typically
    "left hand" vs "right hand" or "left hand" vs "rest". The pipeline
    is the textbook one: CSP spatial filters fitted on training data,
    log-variance features extracted, then LDA classifies.

    This decoder expects pre-filtered Windows (typically bandpassed to
    8-30 Hz, the mu+beta band where motor imagery is most pronounced).
    See `examples/motor_imagery.py` for the standard pipeline wiring.
    """

    def __init__(self, n_csp_components: int = 4):
        self.n_csp_components = n_csp_components
        self._csp: CSPFilters | None = None
        self._classifier: LinearDiscriminantAnalysis | None = None
        self._labels: tuple[str, str] | None = None

    def fit(self, windows: list[Window], labels: list[str]) -> None:
        if len(windows) != len(labels):
            raise ValueError(
                f"windows and labels must have the same length; "
                f"got {len(windows)} and {len(labels)}"
            )
        unique = sorted(set(labels))
        if len(unique) != 2:
            raise ValueError(
                f"MotorImageryDecoder is binary; got labels {unique}"
            )
        self._labels = (unique[0], unique[1])

        windows_a = [w for w, lbl in zip(windows, labels, strict=False) if lbl == unique[0]]
        windows_b = [w for w, lbl in zip(windows, labels, strict=False) if lbl == unique[1]]

        self._csp = fit_csp(windows_a, windows_b, n_components=self.n_csp_components)

        X = np.stack([apply_csp(w, self._csp) for w in windows])
        y = np.array([0 if lbl == unique[0] else 1 for lbl in labels])

        self._classifier = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
        self._classifier.fit(X, y)

    def decode(self, window: Window) -> Decision:
        if self._csp is None or self._classifier is None or self._labels is None:
            raise RuntimeError("decoder is not fitted; call fit() first")

        x = apply_csp(window, self._csp).reshape(1, -1)
        probs = self._classifier.predict_proba(x)[0]
        idx = int(np.argmax(probs))
        return Decision(
            label=self._labels[idx],
            confidence=float(probs[idx]),
            extras={
                "csp_features": x.flatten().tolist(),
                "class_probabilities": dict(zip(self._labels, probs.tolist(), strict=False)),
            },
        )


class FocusDecoder(Decoder):
    """Continuous focus/attention regressor.

    Outputs a scalar in [0, 1] interpreted as engagement level. Built on
    a simple but effective heuristic from the EEG literature: the ratio
    of beta band power to (theta + alpha) band power, averaged over
    frontal channels (Pope, Bogart & Bartolome 1995). We additionally
    fit a per-user calibration so that each session's resting baseline
    maps to ~0.5 and high-engagement training data maps to ~1.0.

    The decoder is deliberately simple. More elaborate focus decoders
    exist, but this one is robust across users and channel counts. It
    is the right default; users who need more can swap in their own.
    """

    FRONTAL_CHANNELS = ("Fp1", "Fp2", "F3", "F4", "Fz", "AF3", "AF4")

    def __init__(self) -> None:
        self._scaler: StandardScaler | None = None
        self._baseline_score: float | None = None
        self._engaged_score: float | None = None
        self._channels_to_use: list[str] | None = None

    def _engagement_index(self, window: Window) -> float:
        if self._channels_to_use is None:
            self._channels_to_use = [
                c for c in window.channel_names if c in self.FRONTAL_CHANNELS
            ] or list(window.channel_names)

        powers = band_powers(window)
        ch_idx = [window.channel_names.index(c) for c in self._channels_to_use]
        # Index order from EEG_BANDS: 0 delta, 1 theta, 2 alpha, 3 beta, ...
        beta = np.exp(powers[3, ch_idx]).mean()
        theta = np.exp(powers[1, ch_idx]).mean()
        alpha = np.exp(powers[2, ch_idx]).mean()
        return float(beta / (theta + alpha + 1e-9))

    def fit(self, windows: list[Window], labels: list[str]) -> None:
        unique = set(labels)
        if unique != {"baseline", "engaged"}:
            raise ValueError(
                f"FocusDecoder expects labels 'baseline' and 'engaged'; got {unique}"
            )
        baseline_idx = [self._engagement_index(w) for w, lbl in zip(windows, labels, strict=False) if lbl == "baseline"]
        engaged_idx = [self._engagement_index(w) for w, lbl in zip(windows, labels, strict=False) if lbl == "engaged"]
        self._baseline_score = float(np.median(baseline_idx))
        self._engaged_score = float(np.median(engaged_idx))

    def decode(self, window: Window) -> Decision:
        if self._baseline_score is None or self._engaged_score is None:
            raise RuntimeError("decoder is not fitted; call fit() first")
        idx = self._engagement_index(window)
        # Map [baseline, engaged] -> [0.5, 1.0], clipped to [0, 1].
        span = self._engaged_score - self._baseline_score
        score = 0.5 if span <= 0 else 0.5 + 0.5 * (idx - self._baseline_score) / span
        score = float(np.clip(score, 0.0, 1.0))
        label = "engaged" if score >= 0.5 else "baseline"
        return Decision(
            label=label,
            confidence=score if label == "engaged" else 1.0 - score,
            extras={"engagement_index": idx, "score": score},
        )
