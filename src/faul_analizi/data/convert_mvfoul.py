"""SoccerNet-MVFoul ek açıklamalarını ortak JSON olay şemasına dönüştürür.

Girdi: ``<mvfoul_root>/<bölüm>/annotations.json`` (bölüm: train, valid, test).
Çıktı: her satırı bir olay olan JSON Lines dosyası. Her olay
``faul_analizi.data.schema.EVENT_SCHEMA``'ya göre doğrulanır.

Etiket eşlemesi:

* ``Offence``: Offence → offence, No offence → no_offence, Between → between.
  Boş değer ``between`` olarak yazılır ve ``notes`` alanına not düşülür.
* ``Severity`` (yalnızca faul/belirsizse): 1.0 → no_card, 2.0 → borderline_no_yellow,
  3.0 → yellow, 4.0 → borderline_yellow_red, 5.0 → red. Faul değilse ``none``.
  Boşsa alan yazılmaz.
* ``Action class``: 8 sınıf küçük harfe çevrilir; ``Dont know`` / boş ise alan yazılmaz.
* ``Handball``: ``label.handball`` (True/False) ayrı ikili görev olarak saklanır.
* ``Clips``: her klip bir açı (en fazla 4). ``view_id`` = klip sırası (0 = canlı yayın).

Kullanım::

    python -m faul_analizi.data.convert_mvfoul --mvfoul-root data/SoccerNet/mvfouls
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from faul_analizi.data.leakage import find_group_leakage
from faul_analizi.data.schema import MAX_VIEWS, SCHEMA_VERSION, validate_event

SOURCE = "mvfoul"
SPLIT_MAP = {"train": "train", "valid": "val", "test": "test"}

OFFENCE_MAP = {
    "offence": "offence",
    "no offence": "no_offence",
    "between": "between",
}
SEVERITY_MAP = {
    "1.0": "no_card",
    "2.0": "borderline_no_yellow",
    "3.0": "yellow",
    "4.0": "borderline_yellow_red",
    "5.0": "red",
}
ACTION_MAP = {
    "tackling": "tackling",
    "standing tackling": "standing_tackling",
    "high leg": "high_leg",
    "holding": "holding",
    "pushing": "pushing",
    "elbowing": "elbowing",
    "challenge": "challenge",
    "dive": "dive",
}
UNKNOWN_ACTIONS = {"", "dont know", "don't know"}

DEFAULT_FPS = 25.0
DEFAULT_CONTACT_FRAME = 75  # MVFoul klipleri 5 sn; faul anı yaklaşık 3. saniyede


class ConversionError(ValueError):
    """Bir olay dönüştürülemediğinde fırlatılır."""


def _norm(value: Any) -> str:
    return str(value if value is not None else "").strip().lower()


def _slug(text: str) -> str:
    text = text.replace("\\", "/").strip("/").lower()
    return re.sub(r"[^a-z0-9]+", "_", text).strip("_")


def _clip_rel_path(clip: Mapping[str, Any], split_dir: str, action_key: str, idx: int) -> str:
    """Klibin ``DATA_DIR``'e göre göreli yolunu döndürür (POSIX ayırıcı)."""
    url = str(clip.get("Url", "")).replace("\\", "/").strip("/")
    parts = [p for p in url.split("/") if p]
    if len(parts) >= 2 and parts[-2].startswith("action_"):
        action_dir, clip_name = parts[-2], parts[-1]
    else:
        action_dir, clip_name = f"action_{action_key}", f"clip_{idx}"
    if not clip_name.endswith(".mp4"):
        clip_name += ".mp4"
    return f"SoccerNet/mvfouls/{split_dir}/{action_dir}/{clip_name}"


def convert_action(
    action_key: str,
    action: Mapping[str, Any],
    split_dir: str,
    *,
    fps: float | None = DEFAULT_FPS,
    contact_frame: int | None = DEFAULT_CONTACT_FRAME,
) -> dict[str, Any]:
    """Tek bir MVFoul eylemini ortak şemadaki olaya çevirir."""
    split = SPLIT_MAP[split_dir]
    notes: list[str] = []

    raw_offence = _norm(action.get("Offence"))
    if raw_offence in OFFENCE_MAP:
        offence = OFFENCE_MAP[raw_offence]
    elif raw_offence == "":
        offence = "between"
        notes.append("MVFoul: Offence alanı boş, between yazıldı")
    else:
        raise ConversionError(f"action_{action_key}: bilinmeyen Offence {action.get('Offence')!r}")

    label: dict[str, Any] = {"offence": offence}

    raw_action = _norm(action.get("Action class"))
    if raw_action in ACTION_MAP:
        label["action"] = ACTION_MAP[raw_action]
    elif raw_action not in UNKNOWN_ACTIONS:
        raise ConversionError(
            f"action_{action_key}: bilinmeyen Action class {action.get('Action class')!r}"
        )

    raw_sev = str(action.get("Severity") or "").strip()
    if offence == "no_offence":
        label["severity"] = "none"
    elif raw_sev in SEVERITY_MAP:
        label["severity"] = SEVERITY_MAP[raw_sev]
    elif raw_sev:
        raise ConversionError(f"action_{action_key}: bilinmeyen Severity {raw_sev!r}")

    raw_hand = _norm(action.get("Handball"))
    if raw_hand:
        label["handball"] = raw_hand == "handball"

    clips = list(action.get("Clips") or [])
    if not clips:
        raise ConversionError(f"action_{action_key}: Clips boş")
    if len(clips) > MAX_VIEWS:
        notes.append(f"MVFoul: {len(clips)} açıdan ilk {MAX_VIEWS} alındı")
        clips = clips[:MAX_VIEWS]

    views = []
    for idx, clip in enumerate(clips):
        view: dict[str, Any] = {
            "view_id": idx,
            "path": _clip_rel_path(clip, split_dir, action_key, idx),
        }
        if fps:
            view["fps"] = float(fps)
        if contact_frame is not None:
            view["contact_frame"] = int(contact_frame)
        cam = str(clip.get("Camera type") or "").strip()
        if cam:
            view["camera_type"] = cam
        speed = clip.get("Replay speed")
        try:
            if speed not in (None, "") and float(speed) > 0:
                view["replay_speed"] = float(speed)
        except (TypeError, ValueError):
            pass
        views.append(view)

    game = str(action.get("UrlLocal") or "").strip()
    group_id = f"mvfoul_game_{_slug(game)}" if game else f"mvfoul_{split_dir}_action_{action_key}"

    event: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "event_id": f"mvfoul_{split}_{action_key}",
        "group_id": group_id,
        "source": SOURCE,
        "split": split,
        "views": views,
        "label": label,
    }
    if notes:
        event["notes"] = "; ".join(notes)

    errors = validate_event(event)
    if errors:
        raise ConversionError(f"action_{action_key}: şema hatası: {errors}")
    return event


def convert_annotations(
    mvfoul_root: Path,
    split: str,
    *,
    fps: float | None = DEFAULT_FPS,
    contact_frame: int | None = DEFAULT_CONTACT_FRAME,
) -> list[dict[str, Any]]:
    """Bir bölümün ``annotations.json`` dosyasını ortak şemaya çevirir.

    ``split`` MVFoul klasör adıdır: ``train``, ``valid`` veya ``test``.
    """
    if split not in SPLIT_MAP:
        raise ValueError(f"Bölüm {sorted(SPLIT_MAP)} içinden olmalı, verilen: {split!r}")
    path = Path(mvfoul_root) / split / "annotations.json"
    with path.open(encoding="utf-8") as f:
        data = json.load(f)
    actions = data.get("Actions") or {}

    def _key(k: str) -> tuple[int, str]:
        return (int(k), k) if str(k).isdigit() else (sys.maxsize, str(k))

    events = [
        convert_action(k, actions[k], split, fps=fps, contact_frame=contact_frame)
        for k in sorted(actions, key=_key)
    ]
    expected = data.get("Number of actions")
    if isinstance(expected, int) and expected != len(events):
        raise ConversionError(
            f"{split}: annotations.json {expected} eylem diyor, {len(events)} dönüştürüldü"
        )
    return events


def write_jsonl(events: Iterable[Mapping[str, Any]], out: Path) -> int:
    """Olayları UTF-8, LF satır sonlu JSON Lines olarak yazar; satır sayısını döndürür."""
    out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with out.open("w", encoding="utf-8", newline="\n") as f:
        for ev in events:
            f.write(json.dumps(ev, ensure_ascii=False) + "\n")
            n += 1
    return n


def summarize(events: list[Mapping[str, Any]]) -> dict[str, Any]:
    """Sınıf dağılımı ve açı sayısı özetini döndürür."""
    return {
        "olay": len(events),
        "offence": dict(Counter(e["label"]["offence"] for e in events)),
        "action": dict(Counter(e["label"].get("action", "-") for e in events)),
        "severity": dict(Counter(e["label"].get("severity", "-") for e in events)),
        "handball": dict(Counter(str(e["label"].get("handball", "-")) for e in events)),
        "acı_sayısı": dict(Counter(len(e["views"]) for e in events)),
        "notlu": sum(1 for e in events if "notes" in e),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="MVFoul -> ortak olay şeması (JSON Lines)")
    parser.add_argument("--mvfoul-root", type=Path, default=Path("data/SoccerNet/mvfouls"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed/mvfoul"))
    parser.add_argument(
        "--split", nargs="+", choices=sorted(SPLIT_MAP), default=["train", "valid", "test"]
    )
    parser.add_argument("--fps", type=float, default=DEFAULT_FPS)
    parser.add_argument(
        "--no-contact", action="store_true", help="contact_frame alanını yazma (varsayılan 75)"
    )
    args = parser.parse_args(argv)

    contact = None if args.no_contact else DEFAULT_CONTACT_FRAME
    all_events: list[dict[str, Any]] = []
    for split in args.split:
        events = convert_annotations(args.mvfoul_root, split, fps=args.fps, contact_frame=contact)
        out = args.out_dir / f"{SPLIT_MAP[split]}.jsonl"
        n = write_jsonl(events, out)
        print(f"{SPLIT_MAP[split]}: {n} olay -> {out}")
        print(json.dumps(summarize(events), ensure_ascii=False, indent=2))
        all_events.extend(events)

    leaks = find_group_leakage(all_events)
    if leaks:
        print(
            f"UYARI: {len(leaks)} maç (group_id) birden fazla bölümde geçiyor. "
            "Resmî MVFoul bölümleri korunuyor; sızıntı analizi için not edin."
        )
    else:
        print("Sızıntı denetimi: bölümler arası ortak maç yok.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
