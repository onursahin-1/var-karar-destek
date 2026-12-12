"""Eğitilmiş (ya da dönüştürülmüş VARS) kontrol noktasını eğitimsiz değerlendirme.

İki iş için kullanılır:

1. **Hazır VARS ağırlıklarıyla deneme** (Aşama 2): ``vars_orijinal`` ile dönüştürülen
   ``model.pt`` doğrudan test kümesinde ölçülür.
2. **1 / 2 / 3+ açı karşılaştırması** (Aşama 3): aynı olaylar, her seferinde ilk *k* açı
   verilerek değerlendirilir. Adil olsun diye yalnızca en az ``--en-az-aci`` açısı olan
   olaylar alınır; "tümü" olayın bütün açılarını kullanır.

Kullanım::

    python -m faul_analizi.evaluation.degerlendir --checkpoint outputs/vars_hazir/model.pt
    python -m faul_analizi.evaluation.degerlendir --checkpoint outputs/.../best.pt \\
        --bolum test --aci-sayilari 1 2 3 0 --en-az-aci 3 --rapor docs/aci-karsilastirma.md

``--aci-sayilari`` içinde 0 = tüm açılar. Çıktı: ``<checkpoint klasörü>/degerlendirme_<bölüm>.json``
(ölçütler + olay başına logitler) ve isteğe bağlı Markdown rapor.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

from faul_analizi.data.dagilim import VARS_CLASSES
from faul_analizi.evaluation.metrics import balanced_accuracy, bootstrap_ci
from faul_analizi.evaluation.sinif import sinif_raporu

#: Eğitimdeki ``val`` bölümü; MVFoul klasör adı ``valid`` olsa da JSONL adı ``val``.
BOLUMLER = ("train", "val", "test")


def default_paths(veri: Path | None, olaylar: Path | None) -> tuple[Path, Path]:
    """``.env``'deki ``DATA_DIR``'a göre video kökü ve olay klasörü."""
    from dotenv import load_dotenv

    load_dotenv()
    veri = veri or Path(os.environ.get("DATA_DIR", "data"))
    return veri, olaylar or veri / "processed" / "mvfoul"


def make_dataset(
    cfg: dict[str, Any],
    veri: Path,
    olaylar: Path,
    bolum: str,
    *,
    alt_kume: str | None = None,
    max_views: int = 4,
    min_views: int = 1,
    limit: int | None = None,
):
    """Kontrol noktasının ön işleme ayarlarıyla değerlendirme veri kümesi (dolgusuz)."""
    from faul_analizi.data.video_dataset import MVFoulClips
    from faul_analizi.training.train import events_path

    d = cfg.get("data", {})
    return MVFoulClips(
        events_path({"events": olaylar, "subset": alt_kume}, bolum),
        veri,
        train=False,
        frames_per_clip=d.get("frames_per_clip", 16),
        start_frame=d.get("start_frame", 63),
        end_frame=d.get("end_frame", 87),
        size=d.get("size", 224),
        resize=d.get("resize"),
        max_views=max_views,
        min_views=min_views,
        pad_views=False,
        limit=limit,
    )


def run(model, dataset, device, num_workers: int = 2) -> dict[str, Any]:
    """Veri kümesini batch 1 ile modelden geçirir (açı sayısı olaydan olaya değişir)."""
    import torch
    from torch.utils.data import DataLoader

    from faul_analizi.training.train import evaluate

    amp = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else None
    loader = DataLoader(dataset, batch_size=1, num_workers=num_workers)
    return evaluate(model, loader, device, amp)


def ozet(r: dict[str, Any]) -> dict[str, Any]:
    """Ölçütler: dengeli doğruluklar, faul/faul değil doğruluğu, %95 GA."""
    y, p = np.array(r["y_offence"]), np.array(r["p_offence"])
    ci = bootstrap_ci(y, p) if len(y) else (0.0, 0.0, 0.0)
    ikili = balanced_accuracy((y > 0).astype(int), (p > 0).astype(int)) if len(y) else 0.0
    return {
        "n": len(y),
        "ba_offence_severity": round(float(r["ba_offence_severity"]), 4),
        "ba_offence_severity_ci95": [round(ci[1], 4), round(ci[2], 4)],
        "ba_action": round(float(r["ba_action"]), 4),
        "leaderboard": round(float(r["leaderboard"]), 4),
        "ba_faul_ikili": round(float(ikili), 4),
        "kirmizi_kart": sinif_raporu(y, p, VARS_CLASSES.index("offence_red")),
    }


def tahminler(r: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "event_id": i,
            "y_offence": yo,
            "y_action": ya,
            "n_views": nv,
            "offence_logits": [round(x, 5) for x in lo],
            "action_logits": [round(x, 5) for x in la],
        }
        for i, yo, ya, nv, lo, la in zip(
            r["event_ids"],
            r["y_offence"],
            r["y_action"],
            r["n_views"],
            r["offence_logits"],
            r["action_logits"],
            strict=True,
        )
    ]


def markdown(sonuc: dict[str, Any]) -> str:
    satirlar = [
        f"# Değerlendirme: {sonuc['checkpoint_adi']} ({sonuc['bolum']})",
        "",
        "`python -m faul_analizi.evaluation.degerlendir` ile üretildi.",
        "",
    ]
    if sonuc.get("alt_kume"):
        satirlar += [f"Alt küme: `{sonuc['alt_kume']}`.", ""]
    if len(sonuc["aci"]) > 1 or sonuc["en_az_aci"] > 1:
        satirlar += [
            f"Açı karşılaştırması: yalnızca en az {sonuc['en_az_aci']} açısı olan olaylar; "
            "her satırda olayın ilk *k* açısı verildi (0. açı canlı yayın görüntüsü).",
            "",
        ]
    satirlar += [
        "| Açı | n | BA faul+kart | %95 GA | BA tür | Lider tablosu | BA faul/değil |",
        "|---|---:|---:|---|---:|---:|---:|",
    ]
    for ad, m in sonuc["aci"].items():
        lo, hi = m["ba_offence_severity_ci95"]
        satirlar.append(
            f"| {ad} | {m['n']} | {m['ba_offence_severity']:.3f} | {lo:.3f}–{hi:.3f} | "
            f"{m['ba_action']:.3f} | {m['leaderboard']:.3f} | {m['ba_faul_ikili']:.3f} |"
        )
    satirlar += ["", "Kırmızı kart (ayrı rapor, #40):", ""]
    satirlar += ["| Açı | n | Tahmin | Duyarlılık | %95 GA | Kesinlik | %95 GA |"]
    satirlar += ["|---|---:|---:|---:|---|---:|---|"]

    def fmt(v, ci):
        return ("-", "-") if v is None else (f"{v:.3f}", f"{ci[0]:.3f}–{ci[1]:.3f}")

    for ad, m in sonuc["aci"].items():
        k = m["kirmizi_kart"]
        d, dci = fmt(k["duyarlilik"], k["duyarlilik_ci95"])
        ke, kci = fmt(k["kesinlik"], k["kesinlik_ci95"])
        satirlar.append(f"| {ad} | {k['n']} | {k['tahmin_edilen']} | {d} | {dci} | {ke} | {kci} |")
    satirlar += [
        "",
        "BA: dengeli doğruluk. Lider tablosu: iki BA'nın ortalaması (SoccerNet MVFoul ölçütü).",
        "",
    ]
    return "\n".join(satirlar)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Kontrol noktasını eğitimsiz değerlendirir")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--bolum", default="test", choices=BOLUMLER)
    p.add_argument("--alt-kume", default=None, help="ör. mudahale")
    p.add_argument(
        "--aci-sayilari", type=int, nargs="+", default=[0], help="0 = tüm açılar; ör. 1 2 3 0"
    )
    p.add_argument("--en-az-aci", type=int, default=None, help="varsayılan: en büyük k")
    p.add_argument("--veri", type=Path, default=None, help="video kökü (DATA_DIR)")
    p.add_argument("--olaylar", type=Path, default=None, help="JSONL klasörü")
    p.add_argument("--cihaz", default="auto")
    p.add_argument("--limit", type=int, default=None, help="hızlı deneme için örnek sınırı")
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--rapor", type=Path, default=None, help="Markdown rapor yolu")
    args = p.parse_args(argv)

    from faul_analizi.models.vars_baseline import load_checkpoint
    from faul_analizi.training.train import pick_device

    device = pick_device(args.cihaz)
    model, cfg, _ = load_checkpoint(args.checkpoint, "cpu")
    model = model.to(device).eval()
    veri, olaylar = default_paths(args.veri, args.olaylar)
    ks = args.aci_sayilari
    en_az = args.en_az_aci or max([1, *[k for k in ks if k]])

    sonuc: dict[str, Any] = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_adi": cfg.get("experiment", args.checkpoint.parent.name),
        "bolum": args.bolum,
        "alt_kume": args.alt_kume,
        "en_az_aci": en_az,
        "aci": {},
    }
    tum_tahminler = {}
    for k in ks:
        ad = "tümü" if k == 0 else str(k)
        ds = make_dataset(
            cfg,
            veri,
            olaylar,
            args.bolum,
            alt_kume=args.alt_kume,
            max_views=k or 4,
            min_views=en_az,
            limit=args.limit,
        )
        r = run(model, ds, device, args.num_workers)
        sonuc["aci"][ad] = ozet(r)
        tum_tahminler[ad] = tahminler(r)
        print(ad, "açı:", json.dumps(sonuc["aci"][ad], ensure_ascii=False), flush=True)

    soneki = f"_{args.alt_kume}" if args.alt_kume else ""
    if ks != [0]:  # açı karşılaştırması tek değerlendirmenin üzerine yazmasın
        soneki += "_aci" + "-".join(str(k) for k in ks)
    out = args.checkpoint.parent / f"degerlendirme_{args.bolum}{soneki}.json"
    out.write_text(
        json.dumps({**sonuc, "tahminler": tum_tahminler}, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Sonuç: {out}")
    if args.rapor:
        args.rapor.parent.mkdir(parents=True, exist_ok=True)
        args.rapor.write_text(markdown(sonuc), encoding="utf-8", newline="\n")
        print(f"Rapor: {args.rapor}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
