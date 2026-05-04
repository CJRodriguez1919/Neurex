"""Benchmarks for CSP fitting and transform.

CSP fit time scales with the number of training windows (linear) and
the number of channels (cubic, due to eigendecomposition). The numbers
here let us catch regressions in either factor.
"""
from __future__ import annotations

from neurex.features.spectral import apply_csp, fit_csp


def test_fit_csp_8ch_40trials(benchmark, motor_imagery_training_set):
    windows, labels = motor_imagery_training_set
    class_a = [w for w, lbl in zip(windows, labels) if lbl == "left"]
    class_b = [w for w, lbl in zip(windows, labels) if lbl == "right"]

    def fit():
        return fit_csp(class_a, class_b, n_components=4)

    benchmark(fit)


def test_apply_csp_per_window(benchmark, motor_imagery_training_set):
    windows, labels = motor_imagery_training_set
    class_a = [w for w, lbl in zip(windows, labels) if lbl == "left"]
    class_b = [w for w, lbl in zip(windows, labels) if lbl == "right"]
    csp = fit_csp(class_a, class_b, n_components=4)

    benchmark(apply_csp, windows[0], csp)
