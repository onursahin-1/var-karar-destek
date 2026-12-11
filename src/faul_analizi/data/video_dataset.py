"""Ortak şemadaki MVFoul olaylarını model girdisine çeviren PyTorch veri kümesi.

Her örnek: ``clips`` (V, C, T, H, W) float, ``mask`` (V,) bool, ``offence_severity`` ve
``action`` sınıf indeksleri. Etiket kuralı ``vars_offence_severity`` ile aynıdır; kural
dışında kalan olaylar (belirsiz, sınırda kart, türü boş) atlanır.

Eğitimde her olaydan rastgele ``train_views`` açı seçilir (VARS: 2). Değerlendirmede tüm
açılar (en fazla ``max_views``) kullanılır, eksikler sıfırla doldurulup maskelenir.
"""

from __future__ import annotations

import json
import random
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from faul_analizi.data.dagilim import VARS_ACTIONS, VARS_CLASSES, vars_offence_severity

KINETICS_MEAN = (0.45, 0.45, 0.45)
KINETICS_STD = (0.225, 0.225, 0.225)


def read_events(path: Path) -> list[dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def labelled(events: Sequence[dict[str, Any]]) -> list[tuple[dict[str, Any], int, int]]:
    """VARS kuralına uyan olayları (olay, faul+kart indeksi, tür indeksi) olarak döndürür."""
    out = []
    for ev in events:
        off = vars_offence_severity(ev)
        if off is None:
            continue
        out.append((ev, VARS_CLASSES.index(off), VARS_ACTIONS.index(ev["label"]["action"])))
    return out


def class_weights(counts: Sequence[int]) -> torch.Tensor:
    """Ters frekans ağırlıkları; ortalaması 1 olacak şekilde ölçeklenir. Boş sınıf 0 alır."""
    c = torch.as_tensor(counts, dtype=torch.float32)
    w = torch.where(c > 0, c.sum() / (len(c) * c.clamp_min(1)), torch.zeros_like(c))
    return w / w[w > 0].mean()


def frame_indices(start: int, end: int, n: int) -> np.ndarray:
    """``[start, end)`` aralığından eşit aralıklı ``n`` kare indeksi."""
    return np.linspace(start, end - 1, n).round().astype(int)


def default_reader(path: Path) -> torch.Tensor:
    """Videoyu (T, H, W, C) uint8 tensör olarak okur (doğrudan PyAV).

    torchvision 0.26 ``read_video``'yu kaldırdığı için sürümden bağımsız PyAV kullanılır.
    """
    import av

    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        frames = [f.to_ndarray(format="rgb24") for f in container.decode(stream)]
    if not frames:
        raise ValueError(f"Video okunamadı veya boş: {path}")
    return torch.from_numpy(np.stack(frames))


def read_window(path: Path, start: int, end: int) -> torch.Tensor:
    """Videonun yalnızca ``[start, end)`` karelerini (T, H, W, C) uint8 olarak okur.

    Uzun yayın kliplerinde tüm videoyu çözmemek için başlangıca yakın bir anahtar
    kareye atlar (seek) ve ``end`` karesine gelince durur. Kare numarası, karenin
    zaman damgası ve akışın kare hızından hesaplanır.
    """
    import av

    start = max(0, int(start))
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        rate = float(stream.average_rate or stream.guessed_rate or 25)
        tb = stream.time_base
        t0 = stream.start_time or 0
        if start > rate and tb:
            target = int((start / rate - 1.0) / tb) + t0
            container.seek(target, stream=stream, backward=True, any_frame=False)
        frames, counter = [], 0
        for frame in container.decode(stream):
            idx = counter if frame.pts is None else round(float((frame.pts - t0) * tb) * rate)
            counter += 1
            if idx < start:
                continue
            if idx >= end:
                break
            frames.append(frame.to_ndarray(format="rgb24"))
    if not frames:
        raise ValueError(f"İstenen kare aralığı videoda yok: {path} [{start}, {end})")
    return torch.from_numpy(np.stack(frames))


def preprocess_clip(
    frames: torch.Tensor,
    idx: np.ndarray,
    size: int = 224,
    *,
    flip: bool = False,
    x0: float = 0.5,
    resize: int | None = None,
) -> torch.Tensor:
    """(T, H, W, C) uint8 kareleri model girdisine (C, T, size, size) çevirir.

    Kısa kenar ``resize`` (verilmezse ``size``) olacak şekilde ölçekler, dikeyde ortadan,
    yatayda ``x0`` konumundan (0 sol, 0,5 orta, 1 sağ) ``size`` × ``size`` kırpar, isteğe
    bağlı yatay çevirir ve Kinetics normalizasyonu uygular. Eğitim ve çıkarım aynı
    fonksiyonu kullanır; böylece ikisi arasında fark oluşmaz.

    VARS'ın yayınlanmış ağırlıkları torchvision'ın MViT dönüşümüyle eğitildi: kısa kenar
    256, ortadan 224 kırpma. O ağırlıklar için ``resize=256`` verilir.
    """
    resize = resize or size
    idx = np.clip(idx, 0, len(frames) - 1)
    x = frames[idx].permute(3, 0, 1, 2).float() / 255.0  # C, T, H, W
    _, _, h, w = x.shape
    if min(h, w) != resize:
        # torchvision ``resize`` ile aynı: uzun kenar aşağı yuvarlanır
        if h <= w:
            new_h, new_w = resize, int(resize * w / h)
        else:
            new_h, new_w = int(resize * h / w), resize
        x = torch.nn.functional.interpolate(
            x, size=(new_h, new_w), mode="bilinear", align_corners=False
        )
        h, w = new_h, new_w
    top = (h - size) // 2
    left = int(round((w - size) * x0))
    x = x[..., top : top + size, left : left + size]
    if flip:
        x = x.flip(-1)
    mean = torch.tensor(KINETICS_MEAN).view(3, 1, 1, 1)
    std = torch.tensor(KINETICS_STD).view(3, 1, 1, 1)
    return (x - mean) / std


def extra_view_ok(view: dict[str, Any]) -> bool:
    """Ek olayın açısı kullanılabilir mi: temas karesi işaretlenmiş olmalı."""
    return view.get("contact_frame") is not None


def read_extra_events(paths: Sequence[Path], split: str) -> list[dict[str, Any]]:
    """Ek olay dosyalarından (ör. ``labels/ek_olaylar.jsonl``) bu bölümün olayları.

    ``split: independent`` olaylar hiçbir zaman eğitime girmez. Temas karesi olmayan
    açılar atılır; hiç açısı kalmayan olay atlanır. Dosya yoksa boş liste döner.
    """
    out = []
    for path in paths:
        path = Path(path)
        if not path.exists():
            continue
        for ev in read_events(path):
            if ev.get("split") in (None, "independent") or ev.get("split") != split:
                continue
            if ev.get("source") == "mvfoul":
                continue
            views = [v for v in ev.get("views", []) if extra_view_ok(v)]
            if views:
                out.append({**ev, "views": views, "_ek": True})
    return out


class MVFoulClips(Dataset):
    def __init__(
        self,
        events_path: Path,
        data_dir: Path,
        *,
        train: bool,
        frames_per_clip: int = 16,
        start_frame: int = 63,
        end_frame: int = 87,
        size: int = 224,
        train_views: int = 2,
        max_views: int = 4,
        min_views: int = 1,
        pad_views: bool = True,
        resize: int | None = None,
        limit: int | None = None,
        reader: Callable[[Path], torch.Tensor] = default_reader,
        window_reader: Callable[[Path, int, int], torch.Tensor] = read_window,
        extra_events: Sequence[dict[str, Any]] = (),
        seed: int = 0,
    ):
        """``min_views``: daha az açısı olan olaylar atlanır (açı sayısı karşılaştırması).

        ``pad_views``: değerlendirmede eksik açılar sıfırla doldurulup maskelenir; ``False``
        ise yalnızca gerçek açılar döner (batch 1 ile kullanılır).

        ``extra_events``: MVFoul'un üstüne eklenen olaylar (``read_extra_events``). Bunların
        videoları farklı uzunlukta ve kare hızında olabilir; her açıdan temas karesinin
        çevresinde MVFoul'daki kadar süre (±0,48 sn) okunur.
        """
        events = read_events(events_path) + list(extra_events)
        self.items = [it for it in labelled(events) if len(it[0]["views"]) >= min_views]
        if limit:
            self.items = self.items[:limit]
        self.data_dir = Path(data_dir)
        self.train = train
        self.idx = frame_indices(start_frame, end_frame, frames_per_clip)
        self.size = size
        self.train_views = train_views
        self.max_views = max_views
        self.pad_views = pad_views
        self.resize = resize
        self.reader = reader
        self.window_reader = window_reader
        self.frames_per_clip = frames_per_clip
        self.half_window_sec = (end_frame - start_frame) / 2 / 25.0
        self.rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self.items)

    def offence_counts(self) -> list[int]:
        return np.bincount([o for _, o, _ in self.items], minlength=len(VARS_CLASSES)).tolist()

    def action_counts(self) -> list[int]:
        return np.bincount([a for _, _, a in self.items], minlength=len(VARS_ACTIONS)).tolist()

    def _clip(self, path: Path, flip: bool, x0: float) -> torch.Tensor:
        return preprocess_clip(
            self.reader(path), self.idx, self.size, flip=flip, x0=x0, resize=self.resize
        )

    def _extra_clip(self, view: dict[str, Any], flip: bool, x0: float) -> torch.Tensor:
        fps = float(view.get("fps") or 25.0)
        half = max(1, round(self.half_window_sec * fps))
        c = int(view["contact_frame"])
        start = max(0, c - half)
        frames = self.window_reader(self.data_dir / view["path"], start, c + half)
        idx = frame_indices(0, len(frames), self.frames_per_clip)
        return preprocess_clip(frames, idx, self.size, flip=flip, x0=x0, resize=self.resize)

    def extra_count(self) -> int:
        return sum(1 for ev, _, _ in self.items if ev.get("_ek"))

    def __getitem__(self, i: int) -> dict[str, Any]:
        ev, off, act = self.items[i]
        views = ev["views"]
        if self.train:
            k = min(self.train_views, len(views))
            chosen = self.rng.sample(range(len(views)), k)
            flip, x0 = self.rng.random() < 0.5, self.rng.random()
            n_slots = self.train_views
        else:
            chosen = list(range(min(len(views), self.max_views)))
            flip, x0 = False, 0.5
            n_slots = self.max_views if self.pad_views else len(chosen)
        if ev.get("_ek"):
            clips = [self._extra_clip(views[j], flip, x0) for j in chosen]
        else:
            clips = [self._clip(self.data_dir / views[j]["path"], flip, x0) for j in chosen]
        mask = torch.zeros(n_slots, dtype=torch.bool)
        mask[: len(clips)] = True
        while len(clips) < n_slots:
            clips.append(torch.zeros_like(clips[0]))
        return {
            "clips": torch.stack(clips),
            "mask": mask,
            "offence_severity": off,
            "action": act,
            "event_id": ev["event_id"],
        }
