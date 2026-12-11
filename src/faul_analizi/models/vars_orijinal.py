"""VARS'ın yayınlanmış ağırlıklarını (``14_model.pth.tar``) eğitimsiz kullanma.

Held ve ark. (CVPRW 2023) sn-mvfoul deposunda mvit_v2_s + dikkat birleştirmeli modelin
ağırlıklarını yayınladı (README'deki Google Drive klasörü, dosya ``14_model.pth.tar``).
O model bizim ``VARSModel``'imizden farklıdır:

* Omurga torchvision ``mvit_v2_s``; sınıflandırma başlığı kaldırılmaz, öznitelik
  Kinetics-400'ün 400 logitidir (sn-mvfoul ``network.fc = Sequential()`` yapar, MViT'in
  başlığı ``head`` olduğu için bu satır etkisizdir).
* Açı birleştirme ``WeightedAggregate``: öznitelikler (400 × 400) matrisle çarpılır,
  açılar arası iç çarpımların ReLU'su normalize edilip açı ağırlığına çevrilir.
* Ortak ``inter`` katmanı, ardından iki başlık (faul+kart 4, tür 8).

Bu modül sn-mvfoul'daki katman adlarını aynen korur; böylece ağırlık dosyası
``strict=True`` ile yüklenir. Sınıf sırası bizimkiyle aynıdır (``VARS_CLASSES``,
``VARS_ACTIONS``). Ön işleme: 63–87 arası 16 kare (bizimkiyle aynı kareler), kısa kenar
256, ortadan 224 kırpma (``data.resize: 256``).

Dönüştürme (ağırlık dosyasını bizim kontrol noktası biçimine çevirir; sonra
``evaluation.degerlendir``, ``uncertainty.kalibre`` ve ``Predictor`` doğrudan kullanır)::

    python -m faul_analizi.models.vars_orijinal \\
        --agirlik data/agirliklar/vars/14_model.pth.tar \\
        --cikti outputs/vars_hazir/model.pt
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from torch import nn

from faul_analizi.data.dagilim import VARS_ACTIONS, VARS_CLASSES

ARCH = "vars_orijinal"
FEAT_DIM = 400  # mvit_v2_s Kinetics-400 logitleri
#: VARS yayınlanmış modelinin ön işleme ve kare ayarları
DATA_DEFAULTS = {"frames_per_clip": 16, "start_frame": 63, "end_frame": 87, "size": 224}
VARS_RESIZE = 256


class WeightedAggregate(nn.Module):
    """sn-mvfoul ``WeightedAggregate``: açılar arası benzerlikten açı ağırlığı.

    Maske yoktur; her örnekte yalnızca gerçek açılar verilmelidir (``VARSOrijinal``
    maskeli girdide örnekleri tek tek işler).
    """

    def __init__(self, model: nn.Module, feat_dim: int = FEAT_DIM):
        super().__init__()
        self.model = model
        self.lifting_net = nn.Sequential()
        self.attention_weights = nn.Parameter(torch.empty(feat_dim, feat_dim).uniform_(-1, 1))
        # sn-mvfoul'da tanımlı ama ileri geçişte kullanılmıyor; ağırlık dosyasında var.
        self.normReLu = nn.Sequential(nn.LayerNorm(feat_dim), nn.ReLU())  # noqa: N815
        self.relu = nn.ReLU()

    def forward(self, clips: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b, v = clips.shape[:2]
        aux = self.lifting_net(self.model(clips.flatten(0, 1)).reshape(b, v, -1))
        aux = aux @ self.attention_weights
        rel = self.relu(aux @ aux.transpose(1, 2))  # (B, V, V)
        w = rel / rel.flatten(1).sum(1).clamp_min(1e-12)[:, None, None]
        w = w.sum(1)  # (B, V); örnek başına toplam 1
        return (aux * w[..., None]).sum(1), w


class ViewMaxAggregate(nn.Module):
    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model
        self.lifting_net = nn.Sequential()

    def forward(self, clips: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b, v = clips.shape[:2]
        aux = self.lifting_net(self.model(clips.flatten(0, 1)).reshape(b, v, -1))
        return aux.max(dim=1).values, aux


class ViewAvgAggregate(ViewMaxAggregate):
    def forward(self, clips: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b, v = clips.shape[:2]
        aux = self.lifting_net(self.model(clips.flatten(0, 1)).reshape(b, v, -1))
        return aux.mean(dim=1), aux


class MVAggregate(nn.Module):
    def __init__(self, model: nn.Module, agr_type: str = "attention", feat_dim: int = FEAT_DIM):
        super().__init__()
        self.agr_type = agr_type
        self.inter = nn.Sequential(
            nn.LayerNorm(feat_dim), nn.Linear(feat_dim, feat_dim), nn.Linear(feat_dim, feat_dim)
        )
        self.fc_offence = nn.Sequential(
            nn.LayerNorm(feat_dim), nn.Linear(feat_dim, feat_dim), nn.Linear(feat_dim, 4)
        )
        self.fc_action = nn.Sequential(
            nn.LayerNorm(feat_dim), nn.Linear(feat_dim, feat_dim), nn.Linear(feat_dim, 8)
        )
        if agr_type == "max":
            self.aggregation_model = ViewMaxAggregate(model)
        elif agr_type == "mean":
            self.aggregation_model = ViewAvgAggregate(model)
        else:
            self.aggregation_model = WeightedAggregate(model, feat_dim)

    def forward(self, clips: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        pooled, _ = self.aggregation_model(clips)
        inter = self.inter(pooled)
        return self.fc_offence(inter), self.fc_action(inter)


class VARSOrijinal(nn.Module):
    """sn-mvfoul ``MVNetwork`` ile aynı katman adları; çıktı bizim modelle aynı sözlük."""

    def __init__(self, backbone: nn.Module, pooling: str = "attention"):
        super().__init__()
        self.mvnetwork = MVAggregate(backbone, pooling, FEAT_DIM)

    def forward(
        self, clips: torch.Tensor, mask: torch.Tensor | None = None
    ) -> dict[str, torch.Tensor]:
        """``clips``: (B, V, C, T, H, W). ``mask`` verilirse sıfır dolgulu açılar atlanır."""
        if mask is None or bool(mask.all()):
            off, act = self.mvnetwork(clips)
        else:
            outs = [self.mvnetwork(clips[i : i + 1, mask[i]]) for i in range(clips.shape[0])]
            off = torch.cat([o for o, _ in outs])
            act = torch.cat([a for _, a in outs])
        return {"offence_severity": off, "action": act}


def build_backbone(pretrained: bool = False) -> nn.Module:
    """sn-mvfoul'daki gibi başlığı yerinde ``mvit_v2_s`` (çıktı 400 boyutlu)."""
    from torchvision.models import video as tvv

    weights = tvv.MViT_V2_S_Weights.KINETICS400_V1 if pretrained else None
    return tvv.mvit_v2_s(weights=weights)


def build(config: Mapping[str, Any]) -> VARSOrijinal:
    cfg = config.get("model", config)
    return VARSOrijinal(
        build_backbone(cfg.get("pretrained", False)), cfg.get("pooling", "attention")
    )


def clean_state_dict(state: Mapping[str, Any]) -> dict[str, torch.Tensor]:
    """``state_dict`` anahtarını bulur, DataParallel'in ``module.`` önekini atar."""
    sd = state.get("state_dict", state.get("model", state))
    return {k.removeprefix("module."): v for k, v in sd.items()}


def load_vars_weights(path: str | Path, *, allow_pickle: bool = False) -> dict[str, torch.Tensor]:
    """Ağırlık dosyasını okur. Önce güvenli kip (``weights_only=True``) denenir.

    Dosyada optimizer/zamanlayıcı nesneleri varsa güvenli kip reddedebilir; dosyanın
    kaynağına güveniyorsanız ``allow_pickle=True`` ile tekrar deneyin.
    """
    try:
        state = torch.load(path, map_location="cpu", weights_only=not allow_pickle)
    except Exception as e:  # pickle.UnpicklingError ve benzerleri
        if allow_pickle:
            raise
        raise RuntimeError(
            f"{path} güvenli kipte açılamadı ({type(e).__name__}). Dosya resmi sn-mvfoul "
            "klasöründen indirildiyse --guvenli-degil ile tekrar deneyin."
        ) from e
    return clean_state_dict(state)


def load_into(model: VARSOrijinal, state_dict: Mapping[str, torch.Tensor]) -> None:
    """Ağırlıkları katı yükler; uyuşmazlıkta eksik/fazla anahtarları anlaşılır yazar."""
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing or unexpected:
        raise RuntimeError(
            "VARS ağırlıkları modelle uyuşmuyor. "
            f"Eksik ({len(missing)}): {missing[:5]} | Fazla ({len(unexpected)}): {unexpected[:5]}"
        )


def to_checkpoint(state_dict: Mapping[str, torch.Tensor], pooling: str = "attention") -> dict:
    """Bizim kontrol noktası biçimi (``train.py``'nin ``best.pt``'si ile aynı anahtarlar)."""
    return {
        "model": dict(state_dict),
        "epoch": None,
        "config": {
            "experiment": "vars_hazir",
            "model": {"arch": ARCH, "pooling": pooling, "pretrained": False},
            "data": {**DATA_DEFAULTS, "resize": VARS_RESIZE},
        },
        "classes": {"offence_severity": VARS_CLASSES, "action": VARS_ACTIONS},
        "kaynak": "sn-mvfoul 14_model.pth.tar (Held ve ark., 2023)",
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="VARS yayınlanmış ağırlıklarını dönüştürür")
    p.add_argument("--agirlik", type=Path, required=True, help="14_model.pth.tar")
    p.add_argument("--cikti", type=Path, default=Path("outputs/vars_hazir/model.pt"))
    p.add_argument("--pooling", default="attention", choices=["attention", "max", "mean"])
    p.add_argument("--guvenli-degil", action="store_true", help="pickle ile yükle")
    args = p.parse_args(argv)

    sd = load_vars_weights(args.agirlik, allow_pickle=args.guvenli_degil)
    model = build({"pooling": args.pooling})
    load_into(model, sd)
    n = sum(p.numel() for p in model.parameters())
    args.cikti.parent.mkdir(parents=True, exist_ok=True)
    torch.save(to_checkpoint(model.state_dict(), args.pooling), args.cikti)
    print(f"Ağırlıklar uyumlu ({n / 1e6:.1f} M parametre) → {args.cikti}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
