"""VARS temel modeli: mvit_v2_s omurga + çok açılı birleştirme + iki başlık.

Referans: Held ve ark., "VARS: Video Assistant Referee System for Automated Soccer
Decision Making from Multiple Views" (CVPRW 2023), sn-mvfoul deposu.

Girdi: ``(B, V, C, T, H, W)`` (B örnek, V açı). Çıktı: iki logit tensörü
``offence_severity`` (4 sınıf) ve ``action`` (8 sınıf).

torch yalnızca ``.[ml]`` ekstrasıyla kurulur; bu modül içe aktarıldığında torch gerekir.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn

from faul_analizi.data.dagilim import VARS_ACTIONS, VARS_CLASSES

FEATURE_DIM = 768  # mvit_v2_s son katman boyutu


class ViewAggregator(nn.Module):
    """Açı özniteliklerini tek vektöre indirir: ``max``, ``mean`` veya ``attention``.

    ``attention``: VARS'taki ağırlıklı birleştirme. Her açı için öğrenilen bir skor,
    yalnızca geçerli açılar üzerinde softmax ile ağırlığa çevrilir.
    """

    def __init__(self, mode: str = "attention", dim: int = FEATURE_DIM):
        super().__init__()
        if mode not in {"max", "mean", "attention"}:
            raise ValueError(f"Bilinmeyen birleştirme: {mode}")
        self.mode = mode
        if mode == "attention":
            self.score = nn.Sequential(nn.Linear(dim, dim // 4), nn.Tanh(), nn.Linear(dim // 4, 1))

    def forward(self, feats: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """``feats``: (B, V, D); ``mask``: (B, V) bool, True = geçerli açı."""
        if mask is None:
            mask = torch.ones(feats.shape[:2], dtype=torch.bool, device=feats.device)
        if self.mode == "max":
            return feats.masked_fill(~mask[..., None], float("-inf")).amax(dim=1)
        if self.mode == "mean":
            m = mask[..., None].to(feats.dtype)
            return (feats * m).sum(1) / m.sum(1).clamp_min(1.0)
        scores = self.score(feats).squeeze(-1).masked_fill(~mask, float("-inf"))
        weights = scores.softmax(dim=1)
        return (feats * weights[..., None]).sum(1)


class VARSModel(nn.Module):
    """Paylaşımlı video omurgası + açı birleştirme + iki sınıflandırma başlığı."""

    def __init__(
        self,
        backbone: nn.Module,
        pooling: str = "attention",
        feat_dim: int = FEATURE_DIM,
        n_offence: int = len(VARS_CLASSES),
        n_action: int = len(VARS_ACTIONS),
        dropout: float = 0.2,
    ):
        super().__init__()
        self.backbone = backbone
        self.aggregate = ViewAggregator(pooling, feat_dim)

        def head(n: int) -> nn.Module:
            return nn.Sequential(
                nn.LayerNorm(feat_dim),
                nn.Dropout(dropout),
                nn.Linear(feat_dim, feat_dim),
                nn.GELU(),
                nn.Linear(feat_dim, n),
            )

        self.offence_head = head(n_offence)
        self.action_head = head(n_action)

    def forward(
        self, clips: torch.Tensor, mask: torch.Tensor | None = None
    ) -> dict[str, torch.Tensor]:
        b, v = clips.shape[:2]
        feats = self.backbone(clips.flatten(0, 1)).reshape(b, v, -1)
        pooled = self.aggregate(feats, mask)
        return {"offence_severity": self.offence_head(pooled), "action": self.action_head(pooled)}


def build_backbone(name: str = "mvit_v2_s", pretrained: bool = True) -> nn.Module:
    """torchvision video omurgası; sınıflandırma başlığı kaldırılır (çıktı: öznitelik)."""
    from torchvision.models import video as tvv

    if name != "mvit_v2_s":
        raise ValueError(f"Desteklenmeyen omurga: {name}")
    weights = tvv.MViT_V2_S_Weights.KINETICS400_V1 if pretrained else None
    model = tvv.mvit_v2_s(weights=weights)
    model.head = nn.Identity()
    return model


def build_model(config: dict[str, Any]) -> nn.Module:
    """Yapılandırmanın ``model`` bölümüne göre modeli oluşturur.

    ``model.arch: vars_orijinal`` ise VARS'ın yayınlanmış ağırlıklarına uyan mimari
    (``vars_orijinal.VARSOrijinal``), aksi hâlde bizim ``VARSModel``.
    """
    cfg = config.get("model", config)
    if cfg.get("arch") == "vars_orijinal":
        from faul_analizi.models import vars_orijinal

        return vars_orijinal.build(cfg)
    backbone = build_backbone(cfg.get("backbone", "mvit_v2_s"), cfg.get("pretrained", True))
    return VARSModel(backbone, pooling=cfg.get("pooling", "attention"))


def load_checkpoint(path: str | Path, device: str | torch.device = "cpu"):
    """``best.pt`` (veya dönüştürülmüş VARS) kontrol noktasını yükler.

    Döndürür: ``(model, config, state)``. ``state`` içinde varsa kalibrasyon değerleri
    (``temperature``, ``threshold``, ``action_threshold``) bulunur.
    """
    state = torch.load(path, map_location=device, weights_only=False)
    cfg = dict(state.get("config", {}))
    cfg["model"] = {**cfg.get("model", {}), "pretrained": False}
    model = build_model(cfg)
    model.load_state_dict(state["model"])
    return model, cfg, state
