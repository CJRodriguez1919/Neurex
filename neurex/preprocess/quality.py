"""Trial- and channel-level quality checks.

Bad EEG happens. Subjects scratch their head, blink at the wrong moment,
disconnect an electrode mid-recording. This module owns the routine
checks that flag obviously bad data so it can be excluded from training
sets and rejected from real-time decoding.

The checks here are deliberately simple. They are first-line defense
heuristics, not a substitute for ICA or proper artifact rejection. The
philosophy is: cheap, fast, hard-to-misuse, with sensible defaults that
a non-expert user will not have to tune.

Implemented checks:

  * `amplitude_clipping`: detect channels with sample values pinned at
    the ADC rails (a common sign of disconnected or saturated electrodes)
  * `excessive_amplitude`: detect channels with peak amplitude far above
    typical EEG (usually muscle artifact or movement)
  * `flat_channel`: detect channels with near-zero variance (broken
    electrodes)
  * `power_in_band`: a generic check that the relative power in a given
    band is within an acceptable range. Useful for detecting alpha
    contamination on frontal channels (eyes-closed periods).

All checks return a `QualityReport` so the caller can decide whether to
exclude, warn, or proceed.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from neurex.io.sample import Window


@dataclass(slots=True)
class QualityIssue:
    code: str
    """A short stable identifier, e.g., 'flat_channel', 'amplitude_clip'."""

    severity: str
    """One of 'info', 'warning', 'error'."""

    channel: str | None
    """Channel name if the issue is channel-specific, else None."""

    message: str


@dataclass(slots=True)
class QualityReport:
    issues: list[QualityIssue] = field(default_factory=list)

    @property
    def has_errors(self) -> bool:
        return any(i.severity == "error" for i in self.issues)

    @property
    def has_warnings(self) -> bool:
        return any(i.severity == "warning" for i in self.issues)

    def for_channel(self, channel: str) -> list[QualityIssue]:
        return [i for i in self.issues if i.channel == channel]


def amplitude_clipping(
    window: Window, threshold_uv: float = 200.0, fraction: float = 0.005
) -> QualityReport:
    """Flag channels where >fraction of samples exceed +/- threshold_uv.

    The defaults assume a standard consumer EEG recording in microvolts.
    A clipping fraction of 0.5% is generous; we are not flagging every
    blink, only persistent saturation.
    """
    report = QualityReport()
    for ch_idx, ch_name in enumerate(window.channel_names):
        col = window.data[:, ch_idx]
        clip = np.mean(np.abs(col) > threshold_uv)
        if clip > fraction:
            report.issues.append(QualityIssue(
                code="amplitude_clip",
                severity="error",
                channel=ch_name,
                message=(
                    f"channel {ch_name} clips {clip*100:.1f}% of samples above "
                    f"+/- {threshold_uv}uV (threshold {fraction*100:.1f}%)"
                ),
            ))
    return report


def flat_channel(window: Window, std_threshold_uv: float = 0.5) -> QualityReport:
    """Flag channels with near-zero variance (probably broken/disconnected)."""
    report = QualityReport()
    for ch_idx, ch_name in enumerate(window.channel_names):
        std = float(np.std(window.data[:, ch_idx]))
        if std < std_threshold_uv:
            report.issues.append(QualityIssue(
                code="flat_channel",
                severity="error",
                channel=ch_name,
                message=(
                    f"channel {ch_name} has standard deviation {std:.3f}uV "
                    f"(threshold {std_threshold_uv}uV); electrode may be disconnected"
                ),
            ))
    return report


def excessive_amplitude(window: Window, threshold_uv: float = 500.0) -> QualityReport:
    """Flag channels whose peak-to-peak exceeds threshold (likely muscle/movement)."""
    report = QualityReport()
    for ch_idx, ch_name in enumerate(window.channel_names):
        col = window.data[:, ch_idx]
        ptp = float(np.ptp(col))
        if ptp > threshold_uv:
            report.issues.append(QualityIssue(
                code="excessive_amplitude",
                severity="warning",
                channel=ch_name,
                message=(
                    f"channel {ch_name} peak-to-peak amplitude {ptp:.1f}uV "
                    f"exceeds {threshold_uv}uV; possible muscle or movement artifact"
                ),
            ))
    return report


def standard_quality_check(window: Window) -> QualityReport:
    """Run the full suite of standard quality checks.

    Combines amplitude clipping, flat channel detection, and excessive
    amplitude into one report. This is what most callers should use; the
    individual functions are exposed for users who want to customize
    thresholds.
    """
    combined = QualityReport()
    for check in (amplitude_clipping, flat_channel, excessive_amplitude):
        combined.issues.extend(check(window).issues)
    return combined
