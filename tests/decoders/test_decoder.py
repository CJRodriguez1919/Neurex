"""Tests for decoders."""
from __future__ import annotations

import numpy as np
import pytest

from neurex.decoders.decoder import FocusDecoder, MotorImageryDecoder


class TestMotorImageryDecoder:
    def test_decode_before_fit_raises(self, alpha_window):
        d = MotorImageryDecoder()
        with pytest.raises(RuntimeError, match="not fitted"):
            d.decode(alpha_window)

    def test_fit_requires_two_classes(self, motor_imagery_dataset):
        windows, _ = motor_imagery_dataset
        d = MotorImageryDecoder()
        with pytest.raises(ValueError, match="binary"):
            d.fit(windows, ["left"] * len(windows))

    def test_fit_rejects_mismatched_lengths(self, motor_imagery_dataset):
        windows, labels = motor_imagery_dataset
        d = MotorImageryDecoder()
        with pytest.raises(ValueError, match="same length"):
            d.fit(windows, labels[:-5])

    def test_decode_produces_valid_decision(self, motor_imagery_dataset, synth_window_factory):
        windows, labels = motor_imagery_dataset
        d = MotorImageryDecoder()
        d.fit(windows, labels)

        test_window = synth_window_factory(seed=999, motor_imagery_class=0)
        decision = d.decode(test_window)

        assert decision.label in {"left", "right"}
        assert 0.0 <= decision.confidence <= 1.0
        # Decoder annotates the decision with explanatory data
        assert "csp_features" in decision.extras
        assert "class_probabilities" in decision.extras
        probs = decision.extras["class_probabilities"]
        assert set(probs.keys()) == {"left", "right"}
        assert abs(sum(probs.values()) - 1.0) < 1e-5

    def test_classifies_above_chance_on_synthetic(
        self, motor_imagery_dataset, synth_window_factory
    ):
        """The whole pipeline should reach > 75% accuracy on synthetic
        motor imagery data. This is a realistic bar; on real data 70-85%
        is publication-worthy."""
        windows, labels = motor_imagery_dataset
        d = MotorImageryDecoder()
        d.fit(windows, labels)

        n_correct = 0
        n_total = 40
        for i in range(20):
            test = synth_window_factory(seed=10000 + i, motor_imagery_class=0)
            if d.decode(test).label == "left":
                n_correct += 1
        for i in range(20):
            test = synth_window_factory(seed=20000 + i, motor_imagery_class=1)
            if d.decode(test).label == "right":
                n_correct += 1

        accuracy = n_correct / n_total
        assert accuracy > 0.75, f"motor imagery decoder accuracy too low: {accuracy:.2f}"


class TestFocusDecoder:
    def test_decode_before_fit_raises(self, alpha_window):
        d = FocusDecoder()
        with pytest.raises(RuntimeError, match="not fitted"):
            d.decode(alpha_window)

    def test_fit_requires_baseline_and_engaged_labels(self, synth_window_factory):
        windows = [synth_window_factory(seed=i) for i in range(10)]
        d = FocusDecoder()
        with pytest.raises(ValueError, match="baseline"):
            d.fit(windows, ["left", "right"] * 5)

    def test_decode_produces_valid_decision(self, synth_window_factory):
        # Mock a realistic focus dataset: low-beta windows for baseline,
        # high-beta windows for engaged. We simulate this by using
        # different alpha amplitudes, which inversely correlates with
        # frontal beta in real heads.
        rng = np.random.default_rng(7)
        baseline_windows = []
        engaged_windows = []
        for _i in range(15):
            baseline_windows.append(
                synth_window_factory(seed=int(rng.integers(1e6)), alpha_amplitude_uv=15.0)
            )
            engaged_windows.append(
                synth_window_factory(seed=int(rng.integers(1e6)), alpha_amplitude_uv=4.0)
            )

        d = FocusDecoder()
        d.fit(baseline_windows + engaged_windows, ["baseline"] * 15 + ["engaged"] * 15)

        test = synth_window_factory(seed=42, alpha_amplitude_uv=5.0)
        decision = d.decode(test)
        assert decision.label in {"baseline", "engaged"}
        assert 0.0 <= decision.confidence <= 1.0
        assert "engagement_index" in decision.extras
        assert "score" in decision.extras
        assert 0.0 <= decision.extras["score"] <= 1.0
