"""Filter Bank Common Spatial Patterns (FBCSP).

FBCSP, Ang et al. 2008, was the winning algorithm at BCI Competition IV
dataset 2a. Where vanilla CSP fits one set of spatial filters on a
single bandpass band (typically 8-30 Hz for motor imagery), FBCSP fits
CSP separately on each of several sub-bands and uses Mutual Information
to select the most discriminative features across bands.

This module implements:

  * The filter bank itself (a set of 4-Hz wide sub-bands by default,
    spanning 4-40 Hz)
  * Per-band CSP fitting
  * Mutual-information-based feature selection across bands
  * A unified `fit` / `transform` API matching scikit-learn conventions

Why this matters in practice: motor imagery patterns shift in frequency
across subjects. One subject's mu desynchronization peaks at 10 Hz;
another's at 14 Hz. A single fixed band misses one of them. The filter
bank captures both and the MI selection picks whichever sub-band carries
the actual information for the subject in front of you.

References:
    Ang KK, Chin ZY, Zhang H, Guan C (2008). Filter Bank Common Spatial
    Pattern (FBCSP) in Brain-Computer Interface. IEEE IJCNN 2008.
    https://doi.org/10.1109/IJCNN.2008.4634130

    Lotte F, Bougrain L, Cichocki A, Clerc M, Congedo M, Rakotomamonjy A,
    Yger F (2018). A review of classification algorithms for EEG-based
    brain-computer interfaces: a 10 year update. J. Neural Eng. 15.
    https://doi.org/10.1088/1741-2552/aab2f2
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.feature_selection import mutual_info_classif

from neurex.features.spectral import CSPFilters, apply_csp, fit_csp
from neurex.io.sample import Window
from neurex.preprocess.filters import FilterSpec, filter_window


@dataclass(slots=True, frozen=True)
class SubBand:
    """A single sub-band in the filter bank."""

    low_hz: float
    high_hz: float

    def to_filter_spec(self, notch_hz: float | None = 50.0) -> FilterSpec:
        return FilterSpec(bandpass=(self.low_hz, self.high_hz), notch_hz=notch_hz)

    @property
    def label(self) -> str:
        return f"{self.low_hz:.1f}-{self.high_hz:.1f}Hz"


def default_filter_bank(
    low_hz: float = 4.0,
    high_hz: float = 40.0,
    width_hz: float = 4.0,
    overlap_hz: float = 0.0,
) -> list[SubBand]:
    """Build the canonical FBCSP filter bank.

    The Ang et al. 2008 paper uses 9 sub-bands of 4 Hz width each,
    spanning 4-40 Hz with no overlap. We expose the parameters because
    in practice you may want narrower bands for narrowband phenomena
    (SSVEP) or wider bands for broadband ones (gamma activity).
    """
    if width_hz <= 0:
        raise ValueError(f"width_hz must be positive, got {width_hz}")
    if overlap_hz >= width_hz:
        raise ValueError(
            f"overlap_hz ({overlap_hz}) must be less than width_hz ({width_hz})"
        )
    step = width_hz - overlap_hz
    bands: list[SubBand] = []
    cursor = low_hz
    while cursor + width_hz <= high_hz + 1e-9:
        bands.append(SubBand(low_hz=cursor, high_hz=cursor + width_hz))
        cursor += step
    return bands


@dataclass(slots=True)
class FBCSPModel:
    """A fitted Filter Bank CSP model.

    The model holds:
      * The list of sub-bands used
      * A fitted CSPFilters per sub-band
      * The indices of the top-k features (selected by mutual information)
        from the concatenated per-band CSP features
    """
    bands: list[SubBand]
    csp_per_band: list[CSPFilters]
    selected_feature_indices: np.ndarray
    n_components_per_band: int
    selected_k: int
    classes: tuple[str, str]
    mi_scores: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))


class FBCSP:
    """Filter Bank Common Spatial Patterns.

    Usage mirrors scikit-learn:

        >>> fbcsp = FBCSP(n_components_per_band=4, k_features=8)
        >>> fbcsp.fit(training_windows, training_labels)
        >>> features = fbcsp.transform(new_window)  # shape (k_features,)

    The transform returns a 1D feature vector ready for any downstream
    classifier. We do not bundle a classifier in here because users may
    want LDA, SVM, gradient boosting, or anything else; FBCSP is the
    feature extractor.
    """

    def __init__(
        self,
        n_components_per_band: int = 4,
        k_features: int = 8,
        bands: list[SubBand] | None = None,
        notch_hz: float | None = 50.0,
    ) -> None:
        self.n_components_per_band = n_components_per_band
        self.k_features = k_features
        self.bands = bands if bands is not None else default_filter_bank()
        self.notch_hz = notch_hz
        self._model: FBCSPModel | None = None

    @property
    def is_fitted(self) -> bool:
        return self._model is not None

    @property
    def model(self) -> FBCSPModel:
        if self._model is None:
            raise RuntimeError("FBCSP is not fitted; call fit() first")
        return self._model

    def fit(self, windows: list[Window], labels: list[str]) -> FBCSP:
        if len(windows) != len(labels):
            raise ValueError(
                f"windows and labels must have the same length; "
                f"got {len(windows)} and {len(labels)}"
            )
        unique = sorted(set(labels))
        if len(unique) != 2:
            raise ValueError(f"FBCSP is binary; got labels {unique}")
        classes = (unique[0], unique[1])

        csp_per_band: list[CSPFilters] = []
        # Per-band CSP features for the training set, shape:
        # (n_trials, n_bands * n_components_per_band)
        per_band_features: list[np.ndarray] = []

        for band in self.bands:
            spec = band.to_filter_spec(notch_hz=self.notch_hz)
            band_windows = [filter_window(w, spec) for w in windows]
            class_a = [w for w, lbl in zip(band_windows, labels, strict=False) if lbl == classes[0]]
            class_b = [w for w, lbl in zip(band_windows, labels, strict=False) if lbl == classes[1]]
            csp = fit_csp(class_a, class_b, n_components=self.n_components_per_band)
            csp_per_band.append(csp)
            feats = np.stack([apply_csp(w, csp) for w in band_windows], axis=0)
            per_band_features.append(feats)

        X = np.concatenate(per_band_features, axis=1)  # (n_trials, n_bands * n_comp)
        y = np.array([0 if lbl == classes[0] else 1 for lbl in labels])

        # Mutual information feature selection. We use sklearn's
        # mutual_info_classif which uses the Kraskov estimator. Note: MI
        # estimation has variance; we set a fixed random_state for
        # reproducibility but in production this should be averaged over
        # multiple seeds. See TODO below.
        # TODO(christian, 2026-04-29): use averaged MI over 5 seeds for
        # more stable feature selection. Tracked in issue #71.
        mi_scores = mutual_info_classif(X, y, random_state=42).astype(np.float32)
        k = min(self.k_features, X.shape[1])
        selected = np.argsort(mi_scores)[::-1][:k]
        # Sort selected indices ascending so feature order is stable
        # across calls regardless of MI ranking ties.
        selected.sort()

        self._model = FBCSPModel(
            bands=self.bands,
            csp_per_band=csp_per_band,
            selected_feature_indices=selected,
            n_components_per_band=self.n_components_per_band,
            selected_k=k,
            classes=classes,
            mi_scores=mi_scores,
        )
        return self

    def transform(self, window: Window) -> np.ndarray:
        """Transform a single window into the selected k feature vector."""
        m = self.model
        per_band_features: list[np.ndarray] = []
        for band, csp in zip(m.bands, m.csp_per_band, strict=False):
            spec = band.to_filter_spec(notch_hz=self.notch_hz)
            filtered = filter_window(window, spec)
            per_band_features.append(apply_csp(filtered, csp))
        features = np.concatenate(per_band_features, axis=0)
        return features[m.selected_feature_indices].astype(np.float32)

    def transform_batch(self, windows: list[Window]) -> np.ndarray:
        """Vectorized transform for batches. Output shape (n_windows, k_features)."""
        return np.stack([self.transform(w) for w in windows], axis=0)
