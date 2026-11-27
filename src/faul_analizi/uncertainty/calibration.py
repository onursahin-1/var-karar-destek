"""Sıcaklık ölçekleme (temperature scaling), ECE ve seçici tahmin yardımcıları."""

from __future__ import annotations

import numpy as np


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Sayısal olarak kararlı softmax."""
    z = np.asarray(logits, dtype=float) / temperature
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def nll(logits: np.ndarray, labels: np.ndarray, temperature: float = 1.0) -> float:
    """Ortalama negatif log-olabilirlik."""
    p = softmax(logits, temperature)
    labels = np.asarray(labels, dtype=int)
    return float(-np.mean(np.log(p[np.arange(len(labels)), labels] + 1e-12)))


def fit_temperature(
    logits: np.ndarray,
    labels: np.ndarray,
    t_min: float = 0.05,
    t_max: float = 10.0,
    num: int = 400,
) -> float:
    """Doğrulama kümesinde NLL'yi en aza indiren sıcaklığı bulur.

    Log-uzayda ızgara araması + altın oran incelmesi; bağımlılık gerektirmez.
    """
    grid = np.exp(np.linspace(np.log(t_min), np.log(t_max), num))
    losses = [nll(logits, labels, t) for t in grid]
    i = int(np.argmin(losses))
    lo = grid[max(i - 1, 0)]
    hi = grid[min(i + 1, num - 1)]
    phi = (np.sqrt(5) - 1) / 2
    for _ in range(60):
        a = hi - phi * (hi - lo)
        b = lo + phi * (hi - lo)
        if nll(logits, labels, a) < nll(logits, labels, b):
            hi = b
        else:
            lo = a
    return float((lo + hi) / 2)


def expected_calibration_error(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    """Beklenen Kalibrasyon Hatası (ECE), eşit genişlikli kutular."""
    probs = np.asarray(probs, dtype=float)
    labels = np.asarray(labels, dtype=int)
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == labels).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(labels)
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        mask = (conf > lo) & (conf <= hi)
        if mask.any():
            ece += mask.sum() / n * abs(correct[mask].mean() - conf[mask].mean())
    return float(ece)


def selective_prediction(probs: np.ndarray, threshold: float) -> tuple[np.ndarray, float]:
    """Güveni eşiğin altındaki örnekleri "inceleme gerekli" olarak işaretler.

    Döndürür: (kabul maskesi, kapsama oranı). Hedef kapsama >= %70.
    """
    conf = np.asarray(probs, dtype=float).max(axis=1)
    accepted = conf >= threshold
    return accepted, float(accepted.mean()) if len(conf) else 0.0
