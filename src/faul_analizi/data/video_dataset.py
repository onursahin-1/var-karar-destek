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
        limit: int | None = None,
        reader: Callable[[Path], torch.Tensor] = default_reader,
        seed: int = 0,
    ):
        self.items = labelled(read_events(events_path))
        if limit:
            self.items = self.items[:limit]
        self.data_dir = Path(data_dir)
        self.train = train
        self.idx = frame_indices(start_frame, end_frame, frames_per_clip)
        self.size = size
        self.train_views = train_views
        self.max_views = max_views
        self.reader = reader
        self.rng = random.Random(seed)
        self.mean = torch.tensor(KINETICS_MEAN).view(3, 1, 1, 1)
        self.std = torch.tensor(KINETICS_STD).view(3, 1, 1, 1)

    def __len__(self) -> int:
        return len(self.items)

    def offence_counts(self) -> list[int]:
        return np.bincount([o for _, o, _ in self.items], minlength=len(VARS_CLASSES)).tolist()

    def action_counts(self) -> list[int]:
        return np.bincount([a for _, _, a in self.items], minlength=len(VARS_ACTIONS)).tolist()

    def _clip(self, path: Path, flip: bool, x0: float) -> torch.Tensor:
        frames = self.reader(path)
        idx = np.clip(self.idx, 0, len(frames) - 1)
        x = frames[idx].permute(3, 0, 1, 2).float() / 255.0  # C, T, H, W
        _, _, h, w = x.shape
        if h != self.size:
            new_w = max(self.size, round(w * self.size / h))
            x = torch.nn.functional.interpolate(
                x, size=(self.size, new_w), mode="bilinear", align_corners=False
            )
            w = new_w
        left = int(round((w - self.size) * x0))
        x = x[..., : self.size, left : left + self.size]
        if flip:
            x = x.flip(-1)
        return (x - self.mean) / self.std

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
            n_slots = self.max_views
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
