import numpy as np

from faul_analizi.uncertainty.calibration import (
    expected_calibration_error,
    fit_temperature,
    selective_prediction,
    softmax,
)


def _overconfident(n=2000, seed=0):
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, 3, n)
    logits = rng.normal(0, 1, (n, 3))
    logits[np.arange(n), labels] += 1.0
    return logits * 4.0, labels  # 4x aşırı güvenli


def test_softmax_rows_sum_to_one():
    p = softmax(np.array([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]]))
    assert np.allclose(p.sum(axis=1), 1.0)


def test_temperature_reduces_ece():
    logits, labels = _overconfident()
    t = fit_temperature(logits, labels)
    assert t > 1.5
    ece_before = expected_calibration_error(softmax(logits), labels)
    ece_after = expected_calibration_error(softmax(logits, t), labels)
    assert ece_after < ece_before


def test_ece_perfect():
    probs = np.array([[1.0, 0.0], [0.0, 1.0]])
    assert expected_calibration_error(probs, np.array([0, 1])) == 0.0


def test_selective_prediction_coverage():
    probs = np.array([[0.9, 0.1], [0.55, 0.45], [0.2, 0.8], [0.5, 0.5]])
    accepted, coverage = selective_prediction(probs, threshold=0.7)
    assert accepted.tolist() == [True, False, True, False]
    assert coverage == 0.5
