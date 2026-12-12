"""Değerlendirme metrikleri: dengeli doğruluk, F1, bootstrap %95 güven aralığı ve McNemar testi."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import numpy as np


def balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Sınıf başına duyarlılıkların ortalaması (yalnızca y_true'da görülen sınıflar)."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    recalls = [np.mean(y_pred[y_true == c] == c) for c in np.unique(y_true)]
    return float(np.mean(recalls))


def f1_per_class(y_true: np.ndarray, y_pred: np.ndarray, labels: Sequence | None = None) -> dict:
    """Sınıf başına F1 puanı.

    ``labels`` verilmezse y_true ve y_pred'de görülen tüm sınıflar alınır. Hiç tahmin
    edilmeyen ya da hiç görülmeyen bir sınıfın F1'i 0 kabul edilir (sıfıra bölme yok).
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if labels is None:
        labels = np.unique(np.concatenate([y_true, y_pred]))
    scores = {}
    for c in labels:
        tp = int(np.sum((y_pred == c) & (y_true == c)))
        fp = int(np.sum((y_pred == c) & (y_true != c)))
        fn = int(np.sum((y_pred != c) & (y_true == c)))
        denom = 2 * tp + fp + fn
        key = c.item() if isinstance(c, np.generic) else c
        scores[key] = 2 * tp / denom if denom else 0.0
    return scores


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, labels: Sequence | None = None) -> float:
    """Sınıf başına F1'lerin ağırlıksız ortalaması (dengesiz sınıflarda doğruluktan anlamlı)."""
    return float(np.mean(list(f1_per_class(y_true, y_pred, labels).values())))


def mcnemar(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    exact: bool | None = None,
) -> dict:
    """İki modelin aynı örneklerdeki doğru/yanlışlarını karşılaştıran McNemar testi.

    ``b``: A doğru, B yanlış; ``c``: A yanlış, B doğru. Yalnızca bu uyuşmayan çiftler sayılır.
    ``exact`` verilmezse b + c < 25 iken kesin (binom) test, aksi halde süreklilik
    düzeltmeli ki-kare (1 serbestlik derecesi) kullanılır. p-değeri iki yönlüdür.
    """
    y_true = np.asarray(y_true)
    a_ok = np.asarray(pred_a) == y_true
    b_ok = np.asarray(pred_b) == y_true
    b = int(np.sum(a_ok & ~b_ok))
    c = int(np.sum(~a_ok & b_ok))
    n = b + c
    if exact is None:
        exact = n < 25
    if n == 0:
        return {"b": 0, "c": 0, "statistic": 0.0, "p_value": 1.0, "method": "exact"}
    if exact:
        k = min(b, c)
        tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
        return {
            "b": b,
            "c": c,
            "statistic": float(k),
            "p_value": min(1.0, 2 * tail),
            "method": "exact",
        }
    stat = max(0, abs(b - c) - 1) ** 2 / n  # b = c iken düzeltme eksiye düşmesin (p = 1)
    p = math.erfc(math.sqrt(stat / 2))  # ki-kare (sd = 1) kuyruk olasılığı
    return {"b": b, "c": c, "statistic": float(stat), "p_value": float(p), "method": "chi2"}


def bootstrap_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metric: Callable[[np.ndarray, np.ndarray], float] = balanced_accuracy,
    n_resamples: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Yüzdelik bootstrap güven aralığı. Döndürür: (nokta tahmini, alt, üst)."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    rng = np.random.default_rng(seed)
    n = len(y_true)
    stats = np.empty(n_resamples)
    for i in range(n_resamples):
        idx = rng.integers(0, n, n)
        stats[i] = metric(y_true[idx], y_pred[idx])
    lo, hi = np.quantile(stats, [alpha / 2, 1 - alpha / 2])
    return metric(y_true, y_pred), float(lo), float(hi)
