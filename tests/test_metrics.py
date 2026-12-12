import numpy as np
import pytest

from faul_analizi.evaluation.metrics import (
    balanced_accuracy,
    bootstrap_ci,
    f1_per_class,
    macro_f1,
    mcnemar,
)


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


def test_f1_per_class_and_macro():
    y_true = np.array([0, 0, 0, 0, 1, 1])
    y_pred = np.array([0, 0, 0, 0, 0, 1])
    f1 = f1_per_class(y_true, y_pred)
    # sınıf 0: tp 4, fp 1, fn 0 → 8/9; sınıf 1: tp 1, fp 0, fn 1 → 2/3
    assert f1[0] == pytest.approx(8 / 9)
    assert f1[1] == pytest.approx(2 / 3)
    assert macro_f1(y_true, y_pred) == pytest.approx((8 / 9 + 2 / 3) / 2)


def test_f1_matches_sklearn():
    from sklearn.metrics import f1_score

    rng = np.random.default_rng(3)
    y_true = rng.integers(0, 4, 300)
    y_pred = np.where(rng.random(300) < 0.6, y_true, rng.integers(0, 4, 300))
    assert macro_f1(y_true, y_pred) == pytest.approx(f1_score(y_true, y_pred, average="macro"))


def test_f1_unpredicted_class_is_zero():
    f1 = f1_per_class(np.array([0, 1, 2]), np.array([0, 1, 1]), labels=[0, 1, 2])
    assert f1[2] == 0.0


def test_mcnemar_exact():
    # A, B'nin yanıldığı 6 örnekte doğru; tersi 1 örnekte. n = 7 < 25 → kesin test.
    y = np.zeros(20, dtype=int)
    a = y.copy()
    b = y.copy()
    b[:6] = 1
    a[6] = 1
    r = mcnemar(y, a, b)
    assert (r["b"], r["c"], r["method"]) == (6, 1, "exact")
    # 2 * P(X <= 1), X ~ Binom(7, 0.5) = 2 * 8 / 128
    assert r["p_value"] == pytest.approx(0.125)


def test_mcnemar_chi2_and_identical():
    y = np.zeros(200, dtype=int)
    a = y.copy()
    b = y.copy()
    b[:40] = 1
    a[40:50] = 1
    r = mcnemar(y, a, b)
    assert (r["b"], r["c"], r["method"]) == (40, 10, "chi2")
    assert r["statistic"] == pytest.approx(29**2 / 50)
    assert r["p_value"] < 0.001
    same = mcnemar(y, a, a)
    assert same["p_value"] == 1.0


def test_mcnemar_chi2_equal_discordant():
    # b = c = 20: iki model arasında fark yok → istatistik 0, p = 1.
    y = np.zeros(100, dtype=int)
    a = y.copy()
    b = y.copy()
    b[:20] = 1
    a[20:40] = 1
    r = mcnemar(y, a, b)
    assert (r["b"], r["c"], r["method"]) == (20, 20, "chi2")
    assert (r["statistic"], r["p_value"]) == (0.0, 1.0)
