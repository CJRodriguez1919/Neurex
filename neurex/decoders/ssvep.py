"""SSVEP decoder via Canonical Correlation Analysis (CCA).

Steady-state visual evoked potentials (SSVEP) appear at the same
frequency as a flickering visual stimulus the user is fixating on. If a
screen has four targets flickering at 8.0, 9.0, 10.0, and 11.0 Hz, an
SSVEP decoder picks which one the user is looking at by detecting which
of those four frequencies is most prominent in the user's occipital EEG.

CCA, Lin et al. 2007, is the standard SSVEP decoder. For each candidate
frequency, build a reference signal made of sin/cos pairs at the
fundamental and a few harmonics, then compute the canonical correlation
between the EEG signal and the reference. The frequency with the largest
correlation wins.

This module provides:

  * `SSVEPReference`: builder for the harmonic reference signal at a
    given frequency
  * `SSVEPDecoder`: a Decoder that classifies windows into one of N
    target frequencies

We deliberately keep this simple. CCA is not the highest-accuracy SSVEP
algorithm in the literature (FBCCA, TRCA, and ensemble TRCA generally
beat it), but it requires no calibration. For applications where users
swap headsets and screens often and you cannot afford a calibration
session, plain CCA is the right default.

References:
    Lin Z, Zhang C, Wu W, Gao X (2007). Frequency Recognition Based on
    Canonical Correlation Analysis for SSVEP-based BCIs. IEEE Trans
    Biomed Eng 54(6).
    https://doi.org/10.1109/TBME.2006.889197

    Bin G, Gao X, Yan Z, Hong B, Gao S (2009). An online multi-channel
    SSVEP-based brain-computer interface using a canonical correlation
    analysis method. J Neural Eng 6(4).

    Chen X, Wang Y, Nakanishi M, Gao X, Jung TP, Gao S (2015). High-speed
    spelling with a noninvasive brain-computer interface. PNAS 112(44).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.cross_decomposition import CCA

from neurex.decoders.decoder import Decision, Decoder
from neurex.io.sample import Window


@dataclass(slots=True, frozen=True)
class SSVEPReference:
    """A canonical reference signal for a target frequency.

    The reference is a (n_samples, 2 * n_harmonics) matrix containing
    sin and cos at the fundamental and its harmonics.
    """
    frequency_hz: float
    n_harmonics: int = 3

    def build(self, n_samples: int, sampling_rate_hz: float) -> np.ndarray:
        t = np.arange(n_samples) / sampling_rate_hz
        cols: list[np.ndarray] = []
        for h in range(1, self.n_harmonics + 1):
            cols.append(np.sin(2 * np.pi * self.frequency_hz * h * t))
            cols.append(np.cos(2 * np.pi * self.frequency_hz * h * t))
        return np.stack(cols, axis=1)


class SSVEPDecoder(Decoder):
    """SSVEP target classifier via canonical correlation analysis.

    Unlike most decoders in this library, SSVEPDecoder is calibration-
    free. Construction takes the list of target frequencies; `fit()` is
    a no-op (we accept it for API compatibility but it does nothing).

    Args:
        frequencies_hz: list of candidate target frequencies (one per
            visual target on screen)
        n_harmonics: number of harmonics in the reference signal. 3 is
            the standard; more captures more energy but is sensitive to
            broadband noise.
    """

    def __init__(self, frequencies_hz: list[float], n_harmonics: int = 3) -> None:
        if not frequencies_hz:
            raise ValueError("at least one target frequency required")
        if any(f <= 0 for f in frequencies_hz):
            raise ValueError(f"all frequencies must be positive, got {frequencies_hz}")
        self.frequencies_hz = list(frequencies_hz)
        self.n_harmonics = n_harmonics
        self._references = [
            SSVEPReference(frequency_hz=f, n_harmonics=n_harmonics) for f in frequencies_hz
        ]

    def fit(self, windows: list[Window], labels: list[str]) -> None:
        # CCA is calibration-free. We accept fit() for the Decoder ABC
        # but do nothing useful with it. If called with non-empty inputs
        # we silently ignore them; this matches the convention in
        # scikit-learn for un-fittable estimators.
        return None

    def decode(self, window: Window) -> Decision:
        sr = window.sampling_rate_hz
        n = window.n_samples
        # Validate that all target frequencies are below Nyquist
        nyquist = sr / 2.0
        for f in self.frequencies_hz:
            if f * self.n_harmonics > nyquist:
                raise ValueError(
                    f"target frequency {f}Hz with {self.n_harmonics} harmonics "
                    f"exceeds Nyquist ({nyquist}Hz) for sampling rate {sr}Hz"
                )

        x = window.data.astype(np.float64)
        scores: list[float] = []
        for ref in self._references:
            r = ref.build(n, sr)
            # CCA between EEG (x) and reference (r). We extract the
            # largest canonical correlation.
            cca = CCA(n_components=1, max_iter=500, tol=1e-6)
            try:
                u, v = cca.fit_transform(x, r)
            except Exception:
                # CCA can fail to converge on highly degenerate inputs
                # (all-zero windows, single-channel data with constant
                # values). In that case, score is 0.
                scores.append(0.0)
                continue
            corr = float(np.corrcoef(u.ravel(), v.ravel())[0, 1])
            scores.append(0.0 if np.isnan(corr) else corr)

        scores_arr = np.asarray(scores, dtype=np.float32)
        # Normalize scores to [0, 1] confidence-style. Argmax wins.
        best = int(np.argmax(scores_arr))
        # Confidence: softmax over the scores. This is a heuristic
        # because CCA correlations are not log-likelihoods, but it
        # gives a reasonable [0, 1] confidence for downstream use.
        exps = np.exp((scores_arr - scores_arr.max()) * 5.0)
        confidence = float(exps[best] / exps.sum())
        return Decision(
            label=f"{self.frequencies_hz[best]:.1f}Hz",
            confidence=confidence,
            extras={
                "scores_per_frequency": dict(
                    zip(
                        [f"{f:.1f}Hz" for f in self.frequencies_hz],
                        scores_arr.tolist(), strict=False,
                    )
                ),
                "raw_correlation": float(scores_arr[best]),
            },
        )
