"""Kontrol noktasını kalibre eder ve "inceleme gerekli" eşiklerini seçer (Aşama 3, #12).

Adımlar (hepsi doğrulama kümesinde seçilir, test kümesinde yalnızca raporlanır):

1. **Sıcaklık ölçekleme**: faul+kart logitleri için NLL'yi en aza indiren ``T``
   (``fit_temperature``). ECE önce/sonra raporlanır.
2. **Karar eşiği** (``threshold``): kalibre edilmiş güven bu eşiğin altındaysa sonuç
   "inceleme gerekli" olur. Doğrulamada kapsama ≥ ``--kapsama`` (varsayılan %70) koşulunu
   sağlayan en yüksek eşik seçilir.
3. **Tür eşiği** (``action_threshold``): müdahale türü güveni bunun altındaysa pozisyon
   modelin kapsamı dışında sayılır (ör. elle oynama) ve sonuç "inceleme gerekli + Kural 12"
   olur. Doğrulamadaki tür güvenlerinin ``--tur-yuzdelik`` yüzdeliği (varsayılan %5).

Üç değer kontrol noktasına yazılır (``temperature``, ``threshold``, ``action_threshold``);
``Predictor.from_checkpoint`` bunları kendiliğinden kullanır.

Kullanım::

    python -m faul_analizi.uncertainty.kalibre --checkpoint outputs/.../seed0/best.pt \\
        --rapor docs/kalibrasyon.md
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from faul_analizi.evaluation.metrics import balanced_accuracy
from faul_analizi.uncertainty.calibration import (
    expected_calibration_error,
    fit_temperature,
    nll,
    selective_prediction,
    softmax,
)

ESIKLER = np.round(np.arange(0.30, 0.951, 0.05), 2)


def secici_tablo(probs: np.ndarray, y: np.ndarray, esikler=ESIKLER) -> list[dict[str, float]]:
    """Her eşik için kapsama ve kabul edilenlerde doğruluk (4 sınıf ve faul/değil)."""
    pred = probs.argmax(1)
    rows = []
    for t in esikler:
        acc, cov = selective_prediction(probs, float(t))
        n = int(acc.sum())
        rows.append(
            {
                "esik": float(t),
                "kapsama": round(cov, 4),
                "n_kabul": n,
                "dogruluk": round(float((pred[acc] == y[acc]).mean()), 4) if n else None,
                "ba": round(balanced_accuracy(y[acc], pred[acc]), 4) if n else None,
                "faul_dogruluk": round(float(((pred[acc] > 0) == (y[acc] > 0)).mean()), 4)
                if n
                else None,
            }
        )
    return rows


def esik_sec(probs: np.ndarray, kapsama: float, esikler=ESIKLER) -> float:
    """Kapsama ≥ ``kapsama`` koşulunu sağlayan en yüksek eşik (yoksa en düşük eşik)."""
    uygun = [float(t) for t in esikler if selective_prediction(probs, float(t))[1] >= kapsama]
    return max(uygun) if uygun else float(min(esikler))


def kalibre(
    val_off: np.ndarray,
    y_val: np.ndarray,
    val_act: np.ndarray,
    *,
    kapsama: float = 0.7,
    tur_yuzdelik: float = 5.0,
) -> dict[str, Any]:
    """Doğrulama logitlerinden ``temperature``, ``threshold``, ``action_threshold``."""
    t = fit_temperature(val_off, y_val)
    p_cal = softmax(val_off, t)
    tur_guven = softmax(val_act).max(1)
    return {
        "temperature": round(float(t), 4),
        "threshold": esik_sec(p_cal, kapsama),
        "action_threshold": round(float(np.percentile(tur_guven, tur_yuzdelik)), 4),
    }


def olcutler(logits: np.ndarray, y: np.ndarray, t: float) -> dict[str, float]:
    return {
        "nll_once": round(nll(logits, y), 4),
        "nll_sonra": round(nll(logits, y, t), 4),
        "ece_once": round(expected_calibration_error(softmax(logits), y), 4),
        "ece_sonra": round(expected_calibration_error(softmax(logits, t), y), 4),
    }


def markdown(s: dict[str, Any]) -> str:
    k = s["kalibrasyon"]
    lines = [
        f"# Kalibrasyon: {s['checkpoint_adi']}",
        "",
        "`python -m faul_analizi.uncertainty.kalibre` ile üretildi. Değerler doğrulama "
        "kümesinde seçildi, test kümesinde ölçüldü.",
        "",
        f"- Sıcaklık T = **{k['temperature']}**",
        f'- "İnceleme gerekli" eşiği (karar güveni) = **{k["threshold"]}** '
        f"(doğrulamada kapsama ≥ %{s['hedef_kapsama'] * 100:.0f})",
        f"- Tür eşiği (kapsam dışı / elle oynama uyarısı) = **{k['action_threshold']}**",
        "",
        "| Bölüm | n | NLL önce | NLL sonra | ECE önce | ECE sonra |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for b in ("val", "test"):
        m = s[b]
        lines.append(
            f"| {b} | {m['n']} | {m['nll_once']} | {m['nll_sonra']} | "
            f"{m['ece_once']} | {m['ece_sonra']} |"
        )
    lines += [
        "",
        "## Seçici tahmin (test, kalibre edilmiş güven)",
        "",
        "| Eşik | Kapsama | Kabul | Doğruluk | BA | Faul/değil doğruluğu |",
        "|---:|---:|---:|---:|---:|---:|",
    ]

    def f(x):
        return "-" if x is None else f"{x:.3f}"

    for r in s["test"]["secici"]:
        isaret = " ◀" if abs(r["esik"] - k["threshold"]) < 1e-9 else ""
        lines.append(
            f"| {r['esik']:.2f}{isaret} | {r['kapsama']:.3f} | {r['n_kabul']} | "
            f"{f(r['dogruluk'])} | {f(r['ba'])} | {f(r['faul_dogruluk'])} |"
        )
    if s.get("elle_oynama"):
        e = s["elle_oynama"]
        lines += [
            "",
            "## Elle oynama pozisyonları",
            "",
            f"MVFoul'da elle oynama işaretli ve VARS etiket kuralına uyan {e['n']} olayın "
            f"{e['kapsam_disi']} tanesinde tür güveni eşiğin altında kaldı (kapsam dışı "
            f"uyarısı). Karşılaştırma: doğrulamadaki tüm olaylarda bu oran "
            f"%{e['genel_oran'] * 100:.1f}.",
        ]
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Sıcaklık ölçekleme ve inceleme eşikleri")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--cikti", type=Path, default=None, help="varsayılan: aynı dosya")
    p.add_argument("--kapsama", type=float, default=0.7)
    p.add_argument("--tur-yuzdelik", type=float, default=5.0)
    p.add_argument("--alt-kume", default=None, help="ör. mudahale (model o alt kümede eğitildiyse)")
    p.add_argument("--veri", type=Path, default=None)
    p.add_argument("--olaylar", type=Path, default=None)
    p.add_argument("--cihaz", default="auto")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--rapor", type=Path, default=None)
    args = p.parse_args(argv)

    import torch

    from faul_analizi.evaluation.degerlendir import default_paths, make_dataset, run
    from faul_analizi.models.vars_baseline import load_checkpoint
    from faul_analizi.training.train import pick_device

    device = pick_device(args.cihaz)
    model, cfg, state = load_checkpoint(args.checkpoint, "cpu")
    model = model.to(device).eval()
    veri, olaylar = default_paths(args.veri, args.olaylar)

    def logits(bolum: str, alt_kume: str | None):
        ds = make_dataset(cfg, veri, olaylar, bolum, alt_kume=alt_kume, limit=args.limit)
        r = run(model, ds, device, args.num_workers)
        return (
            np.array(r["offence_logits"]).reshape(-1, 4),
            np.array(r["y_offence"], dtype=int),
            np.array(r["action_logits"]).reshape(-1, 8),
        )

    v_off, y_v, v_act = logits("val", args.alt_kume)
    t_off, y_t, _ = logits("test", args.alt_kume)
    k = kalibre(v_off, y_v, v_act, kapsama=args.kapsama, tur_yuzdelik=args.tur_yuzdelik)
    T = k["temperature"]
    sonuc: dict[str, Any] = {
        "checkpoint_adi": cfg.get("experiment", args.checkpoint.parent.name),
        "hedef_kapsama": args.kapsama,
        "kalibrasyon": k,
        "val": {"n": len(y_v), **olcutler(v_off, y_v, T)},
        "test": {
            "n": len(y_t),
            **olcutler(t_off, y_t, T),
            "secici": secici_tablo(softmax(t_off, T), y_t),
        },
    }

    hb = []
    for b in ("val", "test"):
        with contextlib.suppress(FileNotFoundError):
            hb.append(logits(b, "elle_oynama")[2])
    hb = [x for x in hb if len(x)]
    if hb:
        hb_conf = softmax(np.concatenate(hb)).max(1)
        sonuc["elle_oynama"] = {
            "n": len(hb_conf),
            "kapsam_disi": int((hb_conf < k["action_threshold"]).sum()),
            "genel_oran": round(float((softmax(v_act).max(1) < k["action_threshold"]).mean()), 4),
        }

    print(json.dumps(sonuc["kalibrasyon"], ensure_ascii=False))
    print("val:", json.dumps(sonuc["val"]), "| test ECE:", sonuc["test"]["ece_sonra"])

    state.update(k)
    state["kalibrasyon"] = {kk: v for kk, v in sonuc.items() if kk != "test"} | {
        "test": {kk: v for kk, v in sonuc["test"].items() if kk != "secici"}
    }
    cikti = args.cikti or args.checkpoint
    torch.save(state, cikti)
    print(f"Kalibrasyon kontrol noktasına yazıldı: {cikti}")
    (cikti.parent / "kalibrasyon.json").write_text(
        json.dumps(sonuc, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if args.rapor:
        args.rapor.parent.mkdir(parents=True, exist_ok=True)
        args.rapor.write_text(markdown(sonuc), encoding="utf-8", newline="\n")
        print(f"Rapor: {args.rapor}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
