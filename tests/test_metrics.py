import numpy as np

from faul_analizi.evaluation.metrics import balanced_accuracy, bootstrap_ci


def test_balanced_accuracy():
    y_true = np.array([0, 0, 0, 0, 1, 1])
    y_pred = np.array([0, 0, 0, 0, 0, 1])
    assert balanced_accuracy(y_true, y_pred) == 0.75


def test_bootstrap_ci_contains_point():
    rng = np.random.default_rng(1)
    y_true = rng.integers(0, 2, 200)
    y_pred = np.where(rng.random(200) < 0.8, y_true, 1 - y_true)
    point, lo, hi = bootstrap_ci(y_true, y_pred, n_resamples=500)
    assert lo <= point <= hi
    assert 0.0 <= lo < hi <= 1.0
