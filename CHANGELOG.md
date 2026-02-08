# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.6.2] - 2026-05-05

### Added
- `neurex.features.fbcsp`: Filter Bank CSP (Ang et al. 2008) with mutual-
  information feature selection across sub-bands. Tracked in #38.
- `neurex.features.riemannian`: SPD covariance manifold computations,
  geometric mean via gradient descent on the manifold, tangent-space
  mapping (Barachant et al. 2012). Tracked in #41.
- `neurex.features.shrinkage`: Ledoit-Wolf and Oracle Approximating
  Shrinkage covariance estimators.
- `neurex.decoders.p300`: P300 decoder with optional SWLDA feature
  selection, baseline correction, and decimation to 24 Hz. Tracked in #44.
- `neurex.decoders.ssvep`: Calibration-free CCA-based SSVEP decoder
  (Lin et al. 2007). Tracked in #45.
- `neurex.preprocess.ica`: FastICA implementation (Hyvarinen 1999) with
  apply/reproject for offline artifact removal.
- `neurex.preprocess.quality`: amplitude clipping, flat channel, and
  excessive amplitude checks with structured QualityReport output.
- `neurex.calibration.session`: full calibration session capture with
  npz+yaml persistence and randomized cue sequencing with no-runs
  constraint.
- `neurex.registry.registry`: filesystem-backed model registry with
  metadata, metrics, and `latest.json` pointers per subject+paradigm.
- `neurex.cli`: full Click-based CLI (`devices`, `check`, `list-models`,
  `inspect`).
- 71 new tests bringing the total to 108. All pass on Linux, macOS, and
  Windows under Python 3.11, 3.12, 3.13.
- Pre-commit hooks (trailing-whitespace, ruff, mypy).
- GitHub Actions: full CI matrix, release workflow with PyPI OIDC,
  docs build via mkdocs.
- mkdocs site at https://docs.neurex.health.

### Changed
- Bumped minimum Python to 3.11 (was 3.10).
- Tightened mypy config to strict mode.
- Filter design now uses Butterworth order 4 by default (was 2). The
  steeper rolloff matters for the 8-30 Hz motor imagery band when 50/60
  Hz line noise is strong; order 2 leaked too much.

### Fixed
- CSP whitening crashed on rank-deficient covariance when one class had
  fewer trials than channels. Now adds a small ridge before
  eigendecomposition. Found by @maintainer during cross-validation on a
  small dataset; tracked in #52.
- `OnlineFilter.process` did not reset state correctly between sessions
  when channel count changed. Now raises explicitly.
- `Pipeline.decisions()` could yield from a stale buffer if `start()`
  was called twice without `stop()` in between. Pipeline now tracks
  state and raises on second start.

## [0.5.4] - 2026-04-12

### Added
- `MotorImageryDecoder` with CSP+LDA pipeline.
- `FocusDecoder` (theta/alpha ratio).
- `ValenceDecoder` (frontal alpha asymmetry).
- Replay board for offline analysis from saved sessions.

### Fixed
- Synthetic board produced incorrect alpha bump when sampling rate was
  not 250 Hz. Now scales correctly across rates.

## [0.5.0] - 2026-03-22

### Added
- Streaming pipeline with stateful causal filter and ring buffer.
- Synthetic board for tests and CI.
- BrainFlow adapter for OpenBCI Cyton, Ganglion, Cyton+Daisy.

### Changed
- Renamed `EEGSample` to `Sample` (drop redundant prefix). Old name
  kept as deprecated alias for one minor version, removed in 0.6.0.

## [0.4.0] - 2026-02-28

### Added
- Initial release of the streaming pipeline.
- Basic CSP feature extraction.
- LSL adapter.

## [0.3.0] - 2026-02-15

Internal milestone (not published to PyPI).

### Added
- Project skeleton, packaging, license, README.

[Unreleased]: https://github.com/CJRodriguez1919/Neurex/compare/v0.6.2...HEAD
[0.6.2]: https://github.com/CJRodriguez1919/Neurex/compare/v0.5.4...v0.6.2
[0.5.4]: https://github.com/CJRodriguez1919/Neurex/compare/v0.5.0...v0.5.4
[0.5.0]: https://github.com/CJRodriguez1919/Neurex/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/CJRodriguez1919/Neurex/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/CJRodriguez1919/Neurex/releases/tag/v0.3.0
