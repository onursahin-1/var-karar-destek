"""Tek pozisyon için CPU çıkarımı: 1–4 açı videosu → karar önerisi, güven, kısa özet.

Masaüstü uygulamanın analiz paneli bu modülü çağırır. Ön işleme eğitimdekiyle aynıdır
(``preprocess_clip``): temas karesinin 12 kare öncesi ile 12 kare sonrası arasından 16
kare alınır (MVFoul'da temas 75. kare, eğitim aralığı 63–87).

Kullanım::

    p = Predictor.from_checkpoint("outputs/.../best.pt")
    sonuc = p.predict(["aci1.mp4", "aci2.mp4", "aci3.mp4"], contact_frames=[75, 75, 75])
    print(sonuc.ozet())

Hız hedefi (#15): 3 açılı pozisyon CPU'da ≤ 5 sn. Ölçüm: ``scripts/benchmark_cpu.py``.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from faul_analizi.app.olay import ACTION_TR
from faul_analizi.data.dagilim import VARS_ACTIONS, VARS_CLASSES
from faul_analizi.data.video_dataset import frame_indices, preprocess_clip, read_window

OFFENCE_SEVERITY_TR = {
    "no_offence": "Faul değil",
    "offence_no_card": "Faul, kart yok",
    "offence_yellow": "Faul, sarı kart",
    "offence_red": "Faul, kırmızı kart",
}
ACTION_NAME_TR = {v: k for k, v in ACTION_TR.items()}

#: Temas karesine göre okunan aralık: [temas - ONCE, temas + SONRA)
ONCE, SONRA = 12, 12
MAX_VIEWS = 4


@dataclass
class Tahmin:
    """Bir pozisyonun analiz sonucu."""

    offence_probs: dict[str, float]
    action_probs: dict[str, float]
    esik: float
    sureler: dict[str, float] = field(default_factory=dict)
    temas_sn: float | None = None

    @property
    def karar(self) -> str:
        return max(self.offence_probs, key=self.offence_probs.get)

    @property
    def karar_guven(self) -> float:
        return self.offence_probs[self.karar]

    @property
    def tur(self) -> str:
        return max(self.action_probs, key=self.action_probs.get)

    @property
    def tur_guven(self) -> float:
        return self.action_probs[self.tur]

    @property
    def faul_olasiligi(self) -> float:
        return 1.0 - self.offence_probs["no_offence"]

    @property
    def inceleme_gerekli(self) -> bool:
        """Güven eşiğin altındaysa karar hakeme bırakılır (seçici tahmin, #12)."""
        return self.karar_guven < self.esik

    def ozet(self) -> str:
        """Analiz panelinde gösterilecek kısa Türkçe özet."""
        satirlar = []
        if self.temas_sn is not None:
            dk, sn = divmod(self.temas_sn, 60)
            satirlar.append(f"Temas anı: {int(dk):02d}:{sn:05.2f}")
        satirlar.append(
            f"Müdahale türü: {ACTION_NAME_TR.get(self.tur, self.tur)} (%{self.tur_guven * 100:.0f})"
        )
        satirlar.append(
            f"Öneri: {OFFENCE_SEVERITY_TR[self.karar]} (güven %{self.karar_guven * 100:.0f}); "
            f"faul olasılığı %{self.faul_olasiligi * 100:.0f}"
        )
        if self.inceleme_gerekli:
            satirlar.append("Güven düşük: karar hakem incelemesine bırakılmalı.")
        return "\n".join(satirlar)

    def to_dict(self) -> dict[str, Any]:
        return {
            "karar": self.karar,
            "karar_guven": round(self.karar_guven, 4),
            "tur": self.tur,
            "tur_guven": round(self.tur_guven, 4),
            "faul_olasiligi": round(self.faul_olasiligi, 4),
            "inceleme_gerekli": self.inceleme_gerekli,
            "offence_probs": {k: round(v, 4) for k, v in self.offence_probs.items()},
            "action_probs": {k: round(v, 4) for k, v in self.action_probs.items()},
            "sureler": self.sureler,
        }


class Predictor:
    """Eğitilmiş VARS modelini CPU'da (veya verilen cihazda) çalıştırır."""

    def __init__(
        self,
        model: nn.Module,
        *,
        size: int = 224,
        frames_per_clip: int = 16,
        temperature: float = 1.0,
        threshold: float = 0.6,
        device: str | torch.device = "cpu",
        reader: Callable[[Path, int, int], torch.Tensor] = read_window,
    ):
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()
        self.size = size
        self.idx = frame_indices(0, ONCE + SONRA, frames_per_clip)
        self.temperature = float(temperature)
        self.threshold = float(threshold)
        self.reader = reader

    @classmethod
    def from_checkpoint(
        cls,
        path: str | Path,
        *,
        threads: int | None = None,
        quantize: bool = False,
        **kwargs: Any,
    ) -> Predictor:
        """``train.py``'nin kaydettiği ``best.pt``'den yükler.

        ``quantize``: doğrusal katmanları int8'e çevirir (dinamik nicemleme). Hızı
        artırabilir, doğruluğu biraz düşürebilir; kullanmadan önce testte ölçülmeli.
        Kontrol noktasında ``temperature`` varsa (kalibrasyon, #12) kullanılır.
        """
        from faul_analizi.models.vars_baseline import build_model

        if threads:
            torch.set_num_threads(threads)
        state = torch.load(path, map_location="cpu", weights_only=False)
        cfg = dict(state.get("config", {}))
        cfg["model"] = {**cfg.get("model", {}), "pretrained": False}
        model = build_model(cfg)
        model.load_state_dict(state["model"])
        if quantize:
            model = quantize_linear(model)
        data = cfg.get("data", {})
        kwargs.setdefault("size", data.get("size", 224))
        kwargs.setdefault("frames_per_clip", data.get("frames_per_clip", 16))
        kwargs.setdefault("temperature", state.get("temperature", 1.0))
        return cls(model, **kwargs)

    def load_clips(
        self, paths: Sequence[str | Path], contact_frames: Sequence[int]
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Açıları okuyup (V, C, T, H, W) tensöre çevirir; okuma ve ön işleme süresiyle."""
        t_read = t_prep = 0.0
        clips = []
        for path, contact in zip(paths, contact_frames, strict=True):
            t0 = time.perf_counter()
            frames = self.reader(Path(path), contact - ONCE, contact + SONRA)
            t1 = time.perf_counter()
            clips.append(preprocess_clip(frames, self.idx, self.size))
            t_read += t1 - t0
            t_prep += time.perf_counter() - t1
        return torch.stack(clips), {"okuma": t_read, "onisleme": t_prep}

    @torch.inference_mode()
    def predict_tensor(self, clips: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
        """(V, C, T, H, W) → (faul+kart olasılıkları (4,), tür olasılıkları (8,))."""
        out = self.model(clips[None].to(self.device), None)
        off = (out["offence_severity"].float() / self.temperature).softmax(-1)[0]
        act = out["action"].float().softmax(-1)[0]
        return off.cpu().numpy(), act.cpu().numpy()

    def predict(
        self,
        paths: Sequence[str | Path],
        contact_frames: Sequence[int] | int = 75,
        fps: float | None = 25.0,
    ) -> Tahmin:
        """1–4 açının videosundan karar önerisi üretir.

        ``contact_frames``: her açı için temas karesi (uygulamada T işareti); tek sayı
        verilirse tüm açılara uygulanır.
        """
        if not 1 <= len(paths) <= MAX_VIEWS:
            raise ValueError(f"1 ile {MAX_VIEWS} arasında açı gerekir, {len(paths)} verildi.")
        if isinstance(contact_frames, int):
            contact_frames = [contact_frames] * len(paths)
        t0 = time.perf_counter()
        clips, sureler = self.load_clips(paths, contact_frames)
        t1 = time.perf_counter()
        off, act = self.predict_tensor(clips)
        sureler["model"] = time.perf_counter() - t1
        sureler["toplam"] = time.perf_counter() - t0
        return Tahmin(
            offence_probs=dict(zip(VARS_CLASSES, off.tolist(), strict=True)),
            action_probs=dict(zip(VARS_ACTIONS, act.tolist(), strict=True)),
            esik=self.threshold,
            sureler={k: round(v, 3) for k, v in sureler.items()},
            temas_sn=contact_frames[0] / fps if fps else None,
        )


def quantize_linear(model: nn.Module) -> nn.Module:
    """Doğrusal katmanlara int8 dinamik nicemleme (yalnızca CPU)."""
    from torch.ao.quantization import quantize_dynamic

    return quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8)
