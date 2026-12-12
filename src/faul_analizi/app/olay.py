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

# MAX_VIEWS şemadan gelir (4): klip_kes.py'nin kestiği 4. açı düşmesin
from faul_analizi.data.schema import MAX_VIEWS, SCHEMA_VERSION, validate_event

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
# Veri kaynağı: arayüz adı -> şemadaki ``source`` değeri (bkz. docs/veri-ekleme.md)
SOURCE_TR = {
    "SoccerNet-v2": "soccernet_v2",
    "TFF / internet": "internet",
    "Ekip çekimi": "team",
}
# Kullanım: eklenen veri varsayılan olarak eğitime girer (az örnekli sınıfları çoğaltmak için)
SPLIT_TR = {
    "Eğitim": "train",
    "Test (bağımsız)": "independent",
}
SOCCERNET_V2_DIR = "soccernet_v2"
MVFOUL_SPLITS = ("train", "val", "test")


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


def soccernet_game(path: Path, data_dir: Path | None) -> str | None:
    """Klip ``<DATA_DIR>/soccernet_v2/<maç yolu>/<klip>`` altındaysa maç yolunu döndürür.

    Maç yolu SoccerNet'teki gibidir (ör. ``england_epl/2014-2015/2015-02-21 - 18-00
    Chelsea 1 - 1 Burnley``); MVFoul'daki ``UrlLocal`` ile aynı olduğu için aynı
    ``group_id`` üretilir.
    """
    if data_dir is None:
        return None
    try:
        rel = Path(path).resolve().relative_to((Path(data_dir) / SOCCERNET_V2_DIR).resolve())
    except ValueError:
        return None
    parts = rel.parts[:-1]
    return "/".join(parts) if parts else None


def mvfoul_group_id(game: str) -> str:
    """MVFoul dönüştürücüsüyle aynı maç grubu: ``mvfoul_game_<slug>``."""
    from faul_analizi.data.convert_mvfoul import _slug

    return f"mvfoul_game_{_slug(game)}"


def load_mvfoul_splits(processed_dir: Path) -> dict[str, str]:
    """``data/processed/mvfoul/{train,val,test}.jsonl`` içinden ``group_id -> split``."""
    splits: dict[str, str] = {}
    for split in MVFOUL_SPLITS:
        for ev in read_events(Path(processed_dir) / f"{split}.jsonl"):
            splits.setdefault(ev["group_id"], ev["split"])
    return splits


def default_mvfoul_dir() -> Path:
    return default_data_dir() / "processed" / "mvfoul"


def resolve_source(
    source: str,
    views: list[ViewMarks],
    data_dir: Path | None,
    mvfoul_splits: dict[str, str] | None,
    requested_split: str = "train",
) -> tuple[str | None, str]:
    """Kaynağa göre ``(group_id, split)`` belirler; sorun varsa ``ValueError``.

    * ``soccernet_v2``: grup maçtan gelir. Maç MVFoul'da varsa split, maçın
      MVFoul'daki split'idir (aynı maç iki bölümde olursa sızıntı olur); yoksa
      istenen split. MVFoul verisi yoksa maçın yeri bilinemez, kayıt reddedilir.
    * ``internet`` / ``team``: istenen split (varsayılan ``train``); grup maç
      bilgisinden üretilir (``None`` döner).
    """
    if source != "soccernet_v2":
        return None, requested_split
    if not views:
        raise ValueError("En az bir video açın.")
    games = {soccernet_game(v.path, data_dir) for v in views}
    if None in games:
        raise ValueError(
            f"SoccerNet-v2 klipleri '{SOCCERNET_V2_DIR}/<maç>/' klasöründe olmalı "
            f"(DATA_DIR altında). Klip SoccerNet-v2'den değilse 'Veri kaynağı'nı "
            f"'TFF / internet' ya da 'Ekip çekimi' yapın."
        )
    if len(games) > 1:
        raise ValueError("Açılar farklı maçlardan geliyor; aynı pozisyonun açılarını açın.")
    if not mvfoul_splits:
        raise ValueError(
            "MVFoul verisi bulunamadı (data/processed/mvfoul). Split belirlenemiyor; "
            "önce MVFoul'u indirip dönüştürün (docs/veri-ekleme.md §2)."
        )
    group = mvfoul_group_id(games.pop())
    return group, mvfoul_splits.get(group, requested_split)


def split_conflict(event: dict[str, Any], events: list[dict[str, Any]]) -> str | None:
    """Aynı maçtan (``group_id``) başka bir olay farklı bölümdeyse uyarı metni döner."""
    for other in events:
        if (
            other.get("group_id") == event["group_id"]
            and other.get("event_id") != event["event_id"]
            and other.get("split") != event["split"]
        ):
            return (
                f"Aynı maçtan bir olay ({other.get('event_id')}) '{other.get('split')}' "
                f"bölümünde. Aynı maçın olayları aynı bölümde olmalı (sızıntı)."
            )
    return None


def build_event(
    draft: EventDraft,
    data_dir: Path | None = None,
    *,
    source: str = "internet",
    split: str = "independent",
    group_id: str | None = None,
    event_id: str | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Taslaktan şemaya uygun olay sözlüğü üretir (doğrulamaz).

    ``group_id`` verilmezse maç ve tarihten üretilir. ``event_id`` verilirse
    (kayıtlı bir olay düzenlenirken) korunur. SoccerNet-v2 olaylarının kimliği
    klipten türetilir; aynı klip ikinci kez eklenirse aynı satır güncellenir.
    """
    now = now or datetime.now(timezone.utc)
    info = {k: v.strip() for k, v in draft.source_info.items() if v and v.strip()}
    group = slugify(" ".join(filter(None, [info.get("match"), info.get("date")])))
    if group == "pozisyon" and draft.views:
        group = slugify(draft.views[0].path.stem)
    if group_id:
        group = group_id
    if event_id is None:
        v0 = draft.views[0] if draft.views else None
        temas = v0.frame(v0.contact_ms) if v0 else None
        if source == "soccernet_v2" and v0:
            # klip_kes.py her pozisyon için ayrı klip keser: kimlik yalnızca klipten
            # türer, aynı klip yeniden işaretlenirse aynı satır güncellenir.
            event_id = f"{group}_{slugify(v0.path.stem)}"
        else:
            # İnternet/ekip videosunda birden çok pozisyon olabilir: temas karesi kimliğe girer
            parcalar = [group, slugify(info.get("minute", ""))]
            if temas is not None:
                parcalar.append(f"k{temas}")
            event_id = "_".join(parcalar + [now.strftime("%Y%m%d%H%M%S")])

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
    if draft.action == "handball":
        label["handball"] = True  # elle oynama alt kümesi bu alana bakar (dagilim.is_handball)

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


def upsert_event(event: dict[str, Any], out_file: Path) -> bool:
    """Olayı doğrular; aynı ``event_id`` dosyada varsa o satırı günceller, yoksa ekler.

    Güncellendiyse ``True`` döner. Dosya baştan yazılır (UTF-8, LF).
    """
    errors = validate_event(event)
    if errors:
        raise ValueError("Olay şemaya uymuyor: " + "; ".join(errors))
    out_file = Path(out_file)
    events = read_events(out_file)
    ids = [e.get("event_id") for e in events]
    if event["event_id"] not in ids:
        append_event(event, out_file)
        return False
    events[ids.index(event["event_id"])] = event
    tmp = out_file.with_suffix(out_file.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        for e in events:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    tmp.replace(out_file)
    return True


def event_to_draft(event: dict[str, Any], data_dir: Path | None) -> EventDraft:
    """Kayıtlı olayı düzenlemek için taslağa çevirir (kareler -> milisaniye)."""
    root = Path(data_dir) if data_dir is not None else Path(".")
    views = []
    for v in event.get("views", []):
        fps = float(v.get("fps") or 25.0)
        marks = ViewMarks(path=root / PurePosixPath(v["path"]), fps=fps)
        for key, attr in (
            ("start_frame", "start_ms"),
            ("contact_frame", "contact_ms"),
            ("end_frame", "end_ms"),
        ):
            if v.get(key) is not None:
                setattr(marks, attr, frame_to_ms(int(v[key]), fps))
        views.append(marks)
    label = event.get("label", {})
    return EventDraft(
        views=views,
        offence=label.get("offence"),
        action=label.get("action"),
        severity=label.get("severity"),
        source_info=dict(event.get("source_info", {})),
        notes=event.get("notes", ""),
        annotator=event.get("annotator", ""),
    )


def event_title(event: dict[str, Any]) -> str:
    """Olay listesinde gösterilecek kısa ad."""
    info = event.get("source_info", {})
    label = event.get("label", {})
    parts = [
        event.get("source", "?"),
        info.get("match") or event.get("group_id", ""),
        f"dk {info['minute']}" if info.get("minute") else "",
        label.get("offence", ""),
        label.get("action", ""),
    ]
    return " · ".join(p for p in parts if p) + f"   [{event.get('event_id', '?')}]"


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
    return Path("labels") / "ek_olaylar.jsonl"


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
