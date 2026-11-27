"""İnceleme aracının Qt'den bağımsız mantığı: işaretler, hizalama, olay kaydı.

Bu modül arayüz olmadan test edilebilir. Oynatıcı (``oynatici.py``) yalnızca
buradaki fonksiyonları çağırır.
"""

from __future__ import annotations

import json
import os
import re
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any

from faul_analizi.data.schema import SCHEMA_VERSION, validate_event

MAX_VIEWS = 3

# Arayüzde gösterilen Türkçe adlar -> şema değerleri
OFFENCE_TR = {"Faul": "offence", "Faul değil": "no_offence", "Belirsiz": "between"}
ACTION_TR = {
    "Kayarak müdahale": "tackling",
    "Ayakta müdahale": "standing_tackling",
    "Yüksek ayak": "high_leg",
    "Tutma": "holding",
    "İtme": "pushing",
    "Dirsek": "elbowing",
    "Mücadele (omuz omuza)": "challenge",
    "Kendini atma": "dive",
    "Elle oynama": "handball",
}
SEVERITY_TR = {
    "Kart yok / ihlal yok": "none",
    "Faul, kart yok": "no_card",
    "Sarı kart": "yellow",
    "Kırmızı kart": "red",
}


@dataclass
class ViewMarks:
    """Bir kamera açısı ve üzerindeki B / T / S işaretleri (milisaniye)."""

    path: Path
    fps: float = 25.0
    start_ms: int | None = None
    contact_ms: int | None = None
    end_ms: int | None = None

    def mark(self, kind: str, ms: int) -> None:
        """``kind``: 'B' (başlangıç), 'T' (temas) veya 'S' (son)."""
        attr = {"B": "start_ms", "T": "contact_ms", "S": "end_ms"}[kind.upper()]
        setattr(self, attr, max(0, int(ms)))

    def frame(self, ms: int | None) -> int | None:
        return None if ms is None else ms_to_frame(ms, self.fps)


@dataclass
class EventDraft:
    """Kaydedilmeyi bekleyen tek bir pozisyon."""

    views: list[ViewMarks] = field(default_factory=list)
    offence: str | None = None
    action: str | None = None
    severity: str | None = None
    source_info: dict[str, str] = field(default_factory=dict)
    notes: str = ""
    annotator: str = ""


def ms_to_frame(ms: int, fps: float) -> int:
    return max(0, round(ms * fps / 1000.0))


def frame_to_ms(frame: int, fps: float) -> int:
    return round(frame * 1000.0 / fps)


def alignment_offsets(views: list[ViewMarks]) -> list[int]:
    """Her açının temas anını ilk işaretli açının temas anına hizalayan kaymalar (ms).

    Dönen değer ``offset[i]``: ortak zamanda ``t`` anında açı ``i`` için
    oynatıcı konumu ``t + offset[i]`` olmalıdır. Temas işareti olmayan açının
    kayması 0'dır.
    """
    ref = next((v.contact_ms for v in views if v.contact_ms is not None), None)
    if ref is None:
        return [0] * len(views)
    return [0 if v.contact_ms is None else v.contact_ms - ref for v in views]


def synced_positions(master_ms: int, master_idx: int, offsets: list[int]) -> list[int]:
    """Ana açının konumuna göre diğer açıların olması gereken konumları (ms, >= 0)."""
    t = master_ms - offsets[master_idx]
    return [max(0, t + off) for off in offsets]


def relative_video_path(path: Path, data_dir: Path | None) -> str:
    """Video yolunu ``DATA_DIR``'e göre göreli, POSIX ayırıcılı yazar.

    Video ``DATA_DIR`` dışındaysa yalnızca dosya adı yazılır; böylece kişisel
    klasör yolları (``C:\\Users\\...``) depoya girmez.
    """
    path = Path(path)
    if data_dir is not None:
        try:
            rel = path.resolve().relative_to(Path(data_dir).resolve())
            return str(PurePosixPath(*rel.parts))
        except ValueError:
            pass
    return path.name


def slugify(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.replace("ı", "i").replace("İ", "I"))
    text = text.encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", "_", text).strip("_") or "pozisyon"


def build_event(
    draft: EventDraft,
    data_dir: Path | None = None,
    *,
    source: str = "internet",
    split: str = "independent",
    now: datetime | None = None,
) -> dict[str, Any]:
    """Taslaktan şemaya uygun olay sözlüğü üretir (doğrulamaz)."""
    now = now or datetime.now(timezone.utc)
    info = {k: v.strip() for k, v in draft.source_info.items() if v and v.strip()}
    group = slugify(" ".join(filter(None, [info.get("match"), info.get("date")])))
    if group == "pozisyon" and draft.views:
        group = slugify(draft.views[0].path.stem)
    event_id = f"{group}_{slugify(info.get('minute', ''))}_{now.strftime('%Y%m%d%H%M%S')}"

    views = []
    for i, v in enumerate(draft.views[:MAX_VIEWS]):
        item: dict[str, Any] = {
            "view_id": i,
            "path": relative_video_path(v.path, data_dir),
            "fps": round(float(v.fps), 3),
        }
        for key, ms in (
            ("start_frame", v.start_ms),
            ("contact_frame", v.contact_ms),
            ("end_frame", v.end_ms),
        ):
            if ms is not None:
                item[key] = v.frame(ms)
        views.append(item)

    label: dict[str, Any] = {}
    if draft.offence:
        label["offence"] = draft.offence
    if draft.action:
        label["action"] = draft.action
    if draft.severity:
        label["severity"] = draft.severity

    event: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "event_id": event_id,
        "group_id": group,
        "source": source,
        "split": split,
        "views": views,
        "label": label,
    }
    if info:
        event["source_info"] = info
    if draft.annotator.strip():
        event["annotator"] = draft.annotator.strip()
    if draft.notes.strip():
        event["notes"] = draft.notes.strip()
    return event


def check_draft(draft: EventDraft) -> list[str]:
    """Kaydetmeden önce kullanıcıya gösterilecek Türkçe uyarılar."""
    problems = []
    if not draft.views:
        problems.append("En az bir video açın.")
    if not any(v.contact_ms is not None for v in draft.views):
        problems.append("Temas anını işaretleyin (T).")
    for i, v in enumerate(draft.views, start=1):
        if v.start_ms is not None and v.end_ms is not None and v.start_ms > v.end_ms:
            problems.append(f"Açı {i}: başlangıç (B), sondan (S) sonra olamaz.")
    if not draft.offence:
        problems.append("Kararı seçin (faul / faul değil / belirsiz).")
    return problems


def append_event(event: dict[str, Any], out_file: Path) -> None:
    """Olayı doğrular ve JSON Lines dosyasına ekler (UTF-8, LF)."""
    errors = validate_event(event)
    if errors:
        raise ValueError("Olay şemaya uymuyor: " + "; ".join(errors))
    out_file = Path(out_file)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with out_file.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(event, ensure_ascii=False) + "\n")


def read_events(path: Path) -> list[dict[str, Any]]:
    path = Path(path)
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


ANGLE_RE = re.compile(r"^(?P<prefix>.+?)_aci\d+", re.IGNORECASE)
VIDEO_EXTS = {".mp4", ".mkv", ".avi", ".mov", ".webm"}


def sibling_angles(path: Path) -> list[Path]:
    """Aynı pozisyonun diğer açılarını bulur (``<ad>_aci1…``, ``<ad>_aci2…``).

    Dosya adı bu kalıpta değilse yalnızca dosyanın kendisini döndürür.
    """
    path = Path(path)
    m = ANGLE_RE.match(path.stem)
    if not m:
        return [path]
    prefix = m.group("prefix").lower()
    found = [
        p
        for p in path.parent.iterdir()
        if p.is_file()
        and p.suffix.lower() in VIDEO_EXTS
        and (mm := ANGLE_RE.match(p.stem))
        and mm.group("prefix").lower() == prefix
    ]
    return sorted(found, key=lambda p: p.name.lower())[:MAX_VIEWS] or [path]


def default_data_dir() -> Path:
    return Path(os.environ.get("DATA_DIR", "data"))


def default_labels_file() -> Path:
    return Path("labels") / "internet_pozisyonlar.jsonl"


def probe_fps(path: Path, fallback: float = 25.0) -> float:
    """Videonun kare hızını OpenCV ile okur; okunamazsa ``fallback`` döner."""
    try:
        import cv2

        cap = cv2.VideoCapture(str(path))
        fps = cap.get(cv2.CAP_PROP_FPS)
        cap.release()
        return float(fps) if fps and 1 <= fps <= 240 else fallback
    except Exception:
        return fallback
