import numpy as np
import pytest

from proctrust.calibration import (accuracy_at_coverage, ece, fit_temperature,
                                   risk_coverage, softmax, threshold_for_accuracy)


def test_ece_zero_when_honest_and_large_when_overconfident():
    rng = np.random.default_rng(0)
    conf = rng.uniform(0, 1, 20000)
    honest = (rng.uniform(0, 1, 20000) < conf).astype(float)
    assert ece(conf, honest)[0] < 0.02
    assert ece(np.full(1000, 0.99), np.r_[np.ones(500), np.zeros(500)])[0] == pytest.approx(0.49)


def test_temperature_fixes_overconfidence():
    rng = np.random.default_rng(1)
    n, C = 4000, 5
    y = rng.integers(0, C, n)
    logits = rng.normal(0, 1, (n, C))
    logits[np.arange(n), y] += 1.0          # some real signal
    logits *= 6                             # but far too sharp
    T = fit_temperature(logits, y)
    assert T > 2
    pred = logits.argmax(1)
    ok = (pred == y).astype(float)
    before = ece(softmax(logits).max(1), ok)[0]
    after = ece(softmax(logits, T).max(1), ok)[0]
    assert after < before / 2
    assert (softmax(logits, T).argmax(1) == pred).all()   # predictions unchanged


def test_risk_coverage_and_accuracy_at_coverage():
    conf = np.array([0.9, 0.8, 0.7, 0.6])
    ok = np.array([1.0, 1.0, 0.0, 0.0])
    cov, acc, aurc = risk_coverage(conf, ok)
    assert cov.tolist() == [0.25, 0.5, 0.75, 1.0]
    assert acc.tolist() == [1.0, 1.0, pytest.approx(2 / 3), 0.5]
    assert accuracy_at_coverage(conf, ok, 0.5) == 1.0
    assert aurc == pytest.approx(np.mean([0, 0, 1 / 3, 0.5]))


def test_threshold_for_accuracy():
    conf = np.array([0.95, 0.9, 0.8, 0.7, 0.6])
    ok = np.array([1, 1, 1, 0, 0], dtype=float)
    assert threshold_for_accuracy(conf, ok, 1.0) == 0.8
    assert threshold_for_accuracy(conf, ok, 0.75) == 0.7
    assert threshold_for_accuracy(np.array([0.9]), np.array([0.0]), 0.5) == 1.0
