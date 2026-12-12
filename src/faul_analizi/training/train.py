"""VARS temel modeli eğitim ve değerlendirme hattı (#8, #9).

Kullanım::

    python -m faul_analizi.training.train --config configs/baseline_vars.yaml
    python -m faul_analizi.training.train --config configs/baseline_vars.yaml --smoke
    python -m faul_analizi.training.train --config configs/mudahale_vars.yaml
    python -m faul_analizi.training.train --config configs/baseline_vars.yaml --alt-kume mudahale

``--smoke``: her bölümden birkaç örnekle 1 epoch, hattın uçtan uca çalıştığını gösterir.

``--alt-kume`` (ya da yapılandırmada ``data.subset``): ``dagilim`` modülünün yazdığı alt
küme dosyalarıyla eğitir: ``<events>/alt_kumeler/<ad>_{train,val,test}.jsonl``
(ör. ``mudahale``: kayarak + ayakta müdahale). Deney adına ``_<ad>`` eklenir.

Çıktı (``eval.output_dir/<deney>/seed<N>/``): ``metrics.json`` (epoch başına kayıp ve
dengeli doğruluklar, en iyi epoch, test sonucu), ``best.pt`` (git dışı),
``test_predictions.json``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from faul_analizi.data.dagilim import VARS_CLASSES
from faul_analizi.evaluation.metrics import balanced_accuracy, bootstrap_ci
from faul_analizi.evaluation.sinif import sinif_raporu

RED = VARS_CLASSES.index("offence_red")


def load_config(path: Path) -> dict[str, Any]:
    """YAML yapılandırmasını okur; ``${DATA_DIR}`` gibi ortam değişkenlerini açar."""
    from dotenv import load_dotenv

    load_dotenv()
    text = Path(path).read_text(encoding="utf-8")
    text = re.sub(r"\$\{(\w+)\}", lambda m: os.environ.get(m.group(1), "data"), text)
    return yaml.safe_load(text)


def set_seed(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def pick_device(name: str = "auto"):
    import torch

    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def events_path(data_cfg: dict[str, Any], split: str) -> Path:
    """Bölümün JSONL yolu; ``subset`` verilmişse ``alt_kumeler/<subset>_<split>.jsonl``."""
    events = Path(data_cfg["events"])
    subset = data_cfg.get("subset")
    path = (
        events / "alt_kumeler" / f"{subset}_{split}.jsonl" if subset else events / f"{split}.jsonl"
    )
    if not path.exists():
        hint = (
            f" Alt kümeleri üretmek için: python -m faul_analizi.data.dagilim --in-dir {events}"
            if subset
            else ""
        )
        raise FileNotFoundError(f"Olay dosyası yok: {path}.{hint}")
    return path


def make_sampler(dataset, kind: str = "none", power: float = 0.5, seed: int = 0):
    """Dengeli örnekleme (#40): az örnekli faul+kart sınıflarını (kırmızı kart) çoğaltır.

    ``kind: balanced``: her örneğin ağırlığı ``1 / sınıf_sayısı ** power``. ``power=1`` tam
    denge (27 kırmızı kart her epoch ~%25 olur, aşırı tekrar); ``0.5`` (varsayılan) daha
    ılımlı. Örnekleme açıkken sınıf ağırlıklı kayıp iki kez düzeltmesin diye
    ``class_weights: false`` önerilir. ``none``: karıştırma (eski davranış).
    """
    if kind in (None, "none"):
        return None
    if kind != "balanced":
        raise ValueError(f"Bilinmeyen sampler: {kind}")
    import torch
    from torch.utils.data import WeightedRandomSampler

    counts = np.asarray(dataset.offence_counts(), dtype=float)
    per_class = np.where(counts > 0, 1.0 / np.maximum(counts, 1) ** power, 0.0)
    weights = [per_class[o] for _, o, _ in dataset.items]
    g = torch.Generator().manual_seed(seed)
    return WeightedRandomSampler(weights, num_samples=len(weights), replacement=True, generator=g)


def erken_dur(epoch: int, best_epoch: int, patience: int | None) -> bool:
    """``patience`` epoch boyunca doğrulama iyileşmediyse ``True`` (erken durdurma).

    İlk tam eğitimde en iyi sonuç 5. epoch'ta geldi, sonraki 25 epoch katkı vermedi;
    ``train.patience`` boş ya da 0 ise eski davranış (tüm epoch'lar) korunur.
    """
    return bool(patience) and epoch - best_epoch >= patience


def make_loaders(cfg: dict[str, Any], seed: int, limit: int | None):
    from torch.utils.data import DataLoader

    from faul_analizi.data.video_dataset import MVFoulClips, read_extra_events

    d, t = cfg["data"], cfg["train"]
    common = {
        "data_dir": Path(d["root"]),
        "frames_per_clip": d.get("frames_per_clip", 16),
        "start_frame": d.get("start_frame", 63),
        "end_frame": d.get("end_frame", 87),
        "size": d.get("size", 224),
        "train_views": d.get("num_views", 2),
        "max_views": d.get("max_views", 4),
        "resize": d.get("resize"),
        "limit": limit,
    }
    extra = d.get("extra_events") or []
    extra = [Path(x) for x in ([extra] if isinstance(extra, str) else extra)]
    sets = {
        split: MVFoulClips(
            events_path(d, split),
            train=split == "train",
            extra_events=read_extra_events(extra, split),
            **({"seed": seed} if split == "train" else {}),
            **common,
        )
        for split in ("train", "val", "test")
    }
    nw = t.get("num_workers", 4)
    sampler = make_sampler(
        sets["train"], t.get("sampler", "none"), t.get("sampler_power", 0.5), seed
    )
    loaders = {
        "train": DataLoader(
            sets["train"],
            batch_size=t["batch_size"],
            shuffle=sampler is None,
            sampler=sampler,
            num_workers=nw,
            drop_last=True,
        ),
        "val": DataLoader(sets["val"], batch_size=t.get("eval_batch_size", 2), num_workers=nw),
        "test": DataLoader(sets["test"], batch_size=t.get("eval_batch_size", 2), num_workers=nw),
    }
    return sets, loaders


def evaluate(model, loader, device, amp_dtype) -> dict[str, Any]:
    import torch

    model.eval()
    y_off, p_off, y_act, p_act, ids, probs = [], [], [], [], [], []
    logits_off, logits_act, n_views = [], [], []
    with torch.no_grad():
        for batch in loader:
            clips = batch["clips"].to(device, non_blocking=True)
            mask = batch["mask"].to(device)
            with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                out = model(clips, mask)
            lo = out["offence_severity"].float().cpu()
            la = out["action"].float().cpu()
            po = lo.softmax(-1)
            logits_off += lo.tolist()
            logits_act += la.tolist()
            n_views += mask.sum(1).cpu().tolist()
            y_off += batch["offence_severity"].tolist()
            p_off += po.argmax(-1).tolist()
            y_act += batch["action"].tolist()
            p_act += la.argmax(-1).tolist()
            ids += list(batch["event_id"])
            probs += po.tolist()
    ba_off = balanced_accuracy(np.array(y_off), np.array(p_off))
    ba_act = balanced_accuracy(np.array(y_act), np.array(p_act))
    return {
        "ba_offence_severity": ba_off,
        "ba_action": ba_act,
        "leaderboard": (ba_off + ba_act) / 2,
        "y_offence": y_off,
        "p_offence": p_off,
        "y_action": y_act,
        "p_action": p_act,
        "event_ids": ids,
        "offence_probs": probs,
        "offence_logits": logits_off,
        "action_logits": logits_act,
        "n_views": n_views,
    }


def _summary(r: dict[str, Any]) -> dict[str, float]:
    return {k: round(float(r[k]), 4) for k in ("ba_offence_severity", "ba_action", "leaderboard")}


def train_one_seed(cfg: dict[str, Any], seed: int, out_dir: Path, *, smoke: bool) -> dict[str, Any]:
    import torch
    from torch import nn

    from faul_analizi.data.video_dataset import class_weights
    from faul_analizi.models.vars_baseline import build_model

    set_seed(seed)
    t = cfg["train"]
    device = pick_device(t.get("device", "auto"))
    limit = 4 if smoke else t.get("limit")
    sets, loaders = make_loaders(cfg, seed, limit)
    model = build_model(cfg).to(device)

    w_off = class_weights(sets["train"].offence_counts()).to(device)
    w_act = class_weights(sets["train"].action_counts()).to(device)
    loss_off = nn.CrossEntropyLoss(weight=w_off if t.get("class_weights", True) else None)
    loss_act = nn.CrossEntropyLoss(weight=w_act if t.get("class_weights", True) else None)

    opt = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
    epochs = 1 if smoke else t["epochs"]
    accum = max(1, t.get("grad_accum", 1))
    steps_total = max(1, epochs * math.ceil(len(loaders["train"]) / accum))
    warmup = min(t.get("warmup_steps", 100), steps_total // 10 + 1)

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, steps_total - warmup)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    amp_dtype = None
    if t.get("amp", True) and device.type == "cuda":
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype == torch.float16)

    out_dir.mkdir(parents=True, exist_ok=True)
    history, best, best_epoch = [], -1.0, -1
    print(
        f"seed {seed} | cihaz {device} | eğitim {len(sets['train'])} / doğrulama "
        f"{len(sets['val'])} / test {len(sets['test'])} örnek "
        f"(ek: {sets['train'].extra_count()}) | {epochs} epoch",
        flush=True,
    )
    for epoch in range(epochs):
        model.train()
        t0, running, n = time.time(), 0.0, 0
        opt.zero_grad(set_to_none=True)
        for step, batch in enumerate(loaders["train"]):
            clips = batch["clips"].to(device, non_blocking=True)
            mask = batch["mask"].to(device)
            y_o = batch["offence_severity"].to(device)
            y_a = batch["action"].to(device)
            with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                out = model(clips, mask)
                loss = loss_off(out["offence_severity"].float(), y_o) + loss_act(
                    out["action"].float(), y_a
                )
            scaler.scale(loss / accum).backward()
            if (step + 1) % accum == 0 or step + 1 == len(loaders["train"]):
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
            running += float(loss.detach())
            n += 1
        val = evaluate(model, loaders["val"], device, amp_dtype)
        rec = {"epoch": epoch + 1, "train_loss": round(running / max(n, 1), 4), **_summary(val)}
        rec["seconds"] = round(time.time() - t0, 1)
        history.append(rec)
        print(json.dumps(rec, ensure_ascii=False), flush=True)
        if val["leaderboard"] > best:
            best, best_epoch = val["leaderboard"], epoch + 1
            torch.save(
                {"model": model.state_dict(), "epoch": best_epoch, "config": cfg},
                out_dir / "best.pt",
            )
        if erken_dur(epoch + 1, best_epoch, t.get("patience")):
            print(
                f"Erken durdurma: {t['patience']} epoch iyileşme yok (en iyi epoch {best_epoch}).",
                flush=True,
            )
            break

    state = torch.load(out_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(state["model"])
    test = evaluate(model, loaders["test"], device, amp_dtype)
    ci = bootstrap_ci(np.array(test["y_offence"]), np.array(test["p_offence"]))
    result = {
        "seed": seed,
        "best_epoch": best_epoch,
        "val_best": round(best, 4),
        "test": _summary(test),
        "test_ba_offence_ci95": [round(v, 4) for v in ci[1:]],
        "test_kirmizi_kart": sinif_raporu(test["y_offence"], test["p_offence"], RED),
        "ek_olay": {k: v.extra_count() for k, v in sets.items()},
        "history": history,
    }
    (out_dir / "metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), "utf-8")
    preds = [
        {"event_id": i, "y": y, "p": p, "probs": [round(x, 4) for x in pr]}
        for i, y, p, pr in zip(
            test["event_ids"],
            test["y_offence"],
            test["p_offence"],
            test["offence_probs"],
            strict=True,
        )
    ]
    (out_dir / "test_predictions.json").write_text(json.dumps(preds), "utf-8")
    print("TEST", json.dumps(result["test"]), flush=True)
    return result


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="VARS temel modeli eğitimi")
    p.add_argument("--config", type=Path, default=Path("configs/baseline_vars.yaml"))
    p.add_argument("--seeds", type=int, nargs="+", default=None)
    p.add_argument("--smoke", action="store_true", help="az örnekle 1 epoch deneme")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument(
        "--alt-kume", default=None, help="alt küme adı, ör. mudahale (alt_kumeler/<ad>_*.jsonl)"
    )
    args = p.parse_args(argv)

    cfg = load_config(args.config)
    if args.epochs:
        cfg["train"]["epochs"] = args.epochs
    if args.alt_kume:
        cfg["data"]["subset"] = args.alt_kume
        if not cfg["experiment"].endswith(f"_{args.alt_kume}"):
            cfg["experiment"] += f"_{args.alt_kume}"
    seeds = args.seeds or ([0] if args.smoke else cfg.get("seeds", [0]))
    root = Path(cfg["eval"]["output_dir"]) / (cfg["experiment"] + ("_smoke" if args.smoke else ""))
    results = [train_one_seed(cfg, s, root / f"seed{s}", smoke=args.smoke) for s in seeds]
    if len(results) > 1:
        keys = ("ba_offence_severity", "ba_action", "leaderboard")
        agg = {
            k: {
                "ortalama": round(float(np.mean([r["test"][k] for r in results])), 4),
                "std": round(float(np.std([r["test"][k] for r in results])), 4),
            }
            for k in keys
        }
        (root / "ozet.json").write_text(json.dumps(agg, ensure_ascii=False, indent=2), "utf-8")
        print("ÖZET", json.dumps(agg, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
