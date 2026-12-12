"""Tek sınıf için ayrı rapor: duyarlılık, kesinlik ve bootstrap %95 GA (#40).

Kırmızı kart (``offence_red``) çok az örnekli olduğu için genel dengeli doğrulukta
kaybolur; bu modül onu ayrıca raporlar. Test kümesinde yalnızca birkaç kırmızı kart
olduğundan güven aralığı geniştir; rapor bunu açıkça göstermek içindir.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from faul_analizi.evaluation.metrics import bootstrap_ci


def _recall(c: int):
    def f(y: np.ndarray, p: np.ndarray) -> float:
        m = y == c
        return float(np.mean(p[m] == c)) if m.any() else float("nan")

    return f


def _precision(c: int):
    def f(y: np.ndarray, p: np.ndarray) -> float:
        m = p == c
        return float(np.mean(y[m] == c)) if m.any() else float("nan")

    return f


def sinif_raporu(y_true, y_pred, c: int, n_resamples: int = 2000) -> dict[str, Any]:
    """``c`` sınıfı için n, tahmin sayısı, duyarlılık / kesinlik ve %95 GA'ları."""
    y, p = np.asarray(y_true), np.asarray(y_pred)
    out: dict[str, Any] = {"n": int((y == c).sum()), "tahmin_edilen": int((p == c).sum())}
    for ad, fn in (("duyarlilik", _recall(c)), ("kesinlik", _precision(c))):
        nokta = fn(y, p)
        if np.isnan(nokta):
            out[ad], out[f"{ad}_ci95"] = None, None
            continue
        _, lo, hi = bootstrap_ci(y, p, metric=_nan_safe(fn), n_resamples=n_resamples)
        out[ad] = round(nokta, 4)
        out[f"{ad}_ci95"] = [round(lo, 4), round(hi, 4)]
    return out


def _nan_safe(fn):
    """Bootstrap örneğinde sınıf hiç yoksa 0 say (GA alt sınırı temkinli kalır)."""

    def g(y, p):
        v = fn(y, p)
        return 0.0 if np.isnan(v) else v

    return g
