"""Tests for P300 and SSVEP decoders."""
from __future__ import annotations

import numpy as np
import pytest

from neurex.decoders.p300 import P300Config, P300Decoder, epoch_to_features
from neurex.decoders.ssvep import SSVEPDecoder, SSVEPReference
from neurex.io.sample import Window


def _synth_p300_window(
    seed: int,
    is_target: bool,
    sampling_rate_hz: float = 250.0,
    pre_ms: float = 100.0,
    post_ms: float = 700.0,
    n_channels: int = 4,
) -> Window:
    """Generate a synthetic P300-like epoch.

    Target trials have a positive deflection at ~300ms post-stimulus,
    centered on the parietal channel. Non-target trials have only
    background EEG.
    """
    rng = np.random.default_rng(seed)
    sr = sampling_rate_hz
    pre_samples = round(pre_ms / 1000 * sr)
    post_samples = round(post_ms / 1000 * sr)
    n_samples = pre_samples + post_samples
    data = (rng.standard_normal((n_samples, n_channels)) * 4.0).astype(np.float32)

    if is_target:
        # Add a P300 wave: gaussian bump centered at 300ms post-stim
        peak_idx = pre_samples + round(0.300 * sr)
        sigma_samples = round(0.060 * sr)
        t = np.arange(n_samples)
        bump = 8.0 * np.exp(-0.5 * ((t - peak_idx) / sigma_samples) ** 2)
        data[:, -1] += bump.astype(np.float32)

    return Window(
        data=data,
        sampling_rate_hz=sr,
        channel_names=tuple(f"ch{i}" for i in range(n_channels)),
    )


def _synth_ssvep_window(
    seed: int,
    target_freq: float,
    sampling_rate_hz: float = 250.0,
    duration_s: float = 4.0,
    n_channels: int = 4,
) -> Window:
    rng = np.random.default_rng(seed)
    sr = sampling_rate_hz
    n_samples = round(duration_s * sr)
    t = np.arange(n_samples) / sr
    data = np.zeros((n_samples, n_channels), dtype=np.float32)
    # Background noise
    data += (rng.standard_normal(data.shape) * 3.0).astype(np.float32)
    # Add the target frequency strongly on the last channel ("Oz")
    sig = 12.0 * np.sin(2 * np.pi * target_freq * t)
    sig += 6.0 * np.sin(2 * np.pi * target_freq * 2 * t)  # second harmonic
    data[:, -1] += sig.astype(np.float32)
    return Window(
        data=data,
        sampling_rate_hz=sr,
        channel_names=tuple(f"ch{i}" for i in range(n_channels)),
    )


class TestP300Decoder:
    def test_decode_before_fit_raises(self):
        d = P300Decoder()
        w = _synth_p300_window(seed=0, is_target=True)
        with pytest.raises(RuntimeError, match="not fitted"):
            d.decode(w)

    def test_fit_requires_target_and_nontarget_labels(self):
        d = P300Decoder()
        windows = [_synth_p300_window(seed=i, is_target=False) for i in range(10)]
        with pytest.raises(ValueError, match="target"):
            d.fit(windows, ["left", "right"] * 5)

    def test_fit_decode_basic(self):
        # Use plain LDA (not SWLDA) to keep this test fast.
        d = P300Decoder(P300Config(use_swlda=False))
        windows: list = []
        labels: list = []
        for i in range(20):
            windows.append(_synth_p300_window(seed=i, is_target=True))
            labels.append("target")
            windows.append(_synth_p300_window(seed=i + 1000, is_target=False))
            labels.append("non-target")
        d.fit(windows, labels)
        # Decode a few held-out windows and check accuracy is above chance.
        n_correct = 0
        n_total = 20
        for i in range(10):
            w = _synth_p300_window(seed=i + 10000, is_target=True)
            if d.decode(w).label == "target":
                n_correct += 1
        for i in range(10):
            w = _synth_p300_window(seed=i + 20000, is_target=False)
            if d.decode(w).label == "non-target":
                n_correct += 1
        assert n_correct / n_total > 0.7

    def test_epoch_to_features_decimation_correct_size(self):
        # 800 ms epoch at 250 Hz = 200 samples. Decimate to ~24 Hz =
        # factor of 10 -> ~20 samples. With 4 channels = ~80 features.
        rng = np.random.default_rng(0)
        epoch = rng.standard_normal((200, 4)).astype(np.float32)
        cfg = P300Config(decimated_rate_hz=24.0)
        feats = epoch_to_features(epoch, sampling_rate_hz=250.0, config=cfg)
        # Decimation factor = round(250/24) = 10. 200/10 = 20 samples.
        # 20 * 4 = 80 features.
        assert feats.shape == (80,)


class TestSSVEPDecoder:
    def test_construction_requires_frequencies(self):
        with pytest.raises(ValueError, match="at least one"):
            SSVEPDecoder(frequencies_hz=[])

    def test_rejects_non_positive_frequencies(self):
        with pytest.raises(ValueError, match="must be positive"):
            SSVEPDecoder(frequencies_hz=[8.0, 0.0, 12.0])

    def test_decoder_picks_correct_frequency(self):
        d = SSVEPDecoder(frequencies_hz=[8.0, 10.0, 12.0, 15.0], n_harmonics=2)
        # Synthesize windows targeting each frequency; verify decoder picks
        # the right one.
        for target in [8.0, 10.0, 12.0, 15.0]:
            w = _synth_ssvep_window(seed=int(target * 100), target_freq=target)
            decision = d.decode(w)
            assert decision.label == f"{target:.1f}Hz"
            assert 0.0 <= decision.confidence <= 1.0

    def test_fit_is_no_op(self):
        d = SSVEPDecoder(frequencies_hz=[8.0, 10.0])
        # Should not raise
        d.fit([], [])

    def test_extras_contain_per_frequency_scores(self):
        d = SSVEPDecoder(frequencies_hz=[8.0, 10.0])
        w = _synth_ssvep_window(seed=42, target_freq=8.0)
        decision = d.decode(w)
        assert "scores_per_frequency" in decision.extras
        scores = decision.extras["scores_per_frequency"]
        assert set(scores.keys()) == {"8.0Hz", "10.0Hz"}

    def test_rejects_frequency_above_nyquist(self):
        d = SSVEPDecoder(frequencies_hz=[100.0], n_harmonics=2)
        # 100 Hz with 2 harmonics = 200 Hz, above Nyquist (125 Hz) at sr=250
        w = _synth_ssvep_window(seed=0, target_freq=10.0)
        with pytest.raises(ValueError, match="Nyquist"):
            d.decode(w)


class TestSSVEPReference:
    def test_reference_shape(self):
        ref = SSVEPReference(frequency_hz=10.0, n_harmonics=3)
        sig = ref.build(n_samples=500, sampling_rate_hz=250.0)
        # 3 harmonics x 2 (sin + cos) = 6 columns
        assert sig.shape == (500, 6)

    def test_reference_orthogonal_within_one_harmonic(self):
        # Sin and cos at the same frequency are orthogonal over an
        # integer number of cycles.
        ref = SSVEPReference(frequency_hz=10.0, n_harmonics=1)
        n = 250  # 1 second at 250 Hz = exactly 10 cycles
        sig = ref.build(n_samples=n, sampling_rate_hz=250.0)
        # Inner product of sin and cos columns should be near zero
        ip = float(np.dot(sig[:, 0], sig[:, 1]))
        assert abs(ip) < 1.0
