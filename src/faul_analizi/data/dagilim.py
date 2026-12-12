"""Sınıf dağılımı analizi ve alt küme ayırma (İP-1, #7).

Girdi: ``convert_mvfoul`` çıktısı olan JSON Lines dosyaları
(``data/processed/mvfoul/{train,val,test}.jsonl``).

Çıktılar:

* Markdown rapor (yalnızca sayılar; video ya da ham etiket içermez).
* Alt kümeler (git dışı, ``data/processed/mvfoul/alt_kumeler/``):
  ``mudahale_<bölüm>.jsonl`` (kayarak + ayakta müdahale) ve
  ``elle_oynama_<bölüm>.jsonl``.

VARS temel modelinin etiket kuralı (``vars_offence_severity``) da buradadır, böylece
eğitim ve analiz aynı kuralı kullanır.

Kullanım::

    python -m faul_analizi.data.dagilim --in-dir data/processed/mvfoul \
        --rapor docs/sinif-dagilimi.md --ek labels/ek_olaylar.jsonl

``--ek`` verilirse rapora "MVFoul + ek" bölümü eklenir: eklemeden önceki ve sonraki
sayılar yan yana (#39). ``independent`` olaylar sayılmaz; eğitime de girmezler.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from faul_analizi.data.convert_mvfoul import write_jsonl
from faul_analizi.data.schema import ACTION_CLASSES, OFFENCE_CLASSES, SEVERITY_CLASSES

SPLIT_ORDER = ["train", "val", "test"]

# VARS (Held vd., 2023) 4 sınıflı "faul + kart" etiketi
VARS_CLASSES = ["no_offence", "offence_no_card", "offence_yellow", "offence_red"]
VARS_ACTIONS = [a for a in ACTION_CLASSES if a != "handball"]

TACKLE_ACTIONS = {"tackling", "standing_tackling"}

TR = {
    "offence": "Faul",
    "no_offence": "Faul değil",
    "between": "Belirsiz",
    "none": "Yok (faul değil)",
    "no_card": "Kart yok",
    "borderline_no_yellow": "Kart yok / sarı arası",
    "yellow": "Sarı",
    "borderline_yellow_red": "Sarı / kırmızı arası",
    "red": "Kırmızı",
    "tackling": "Kayarak müdahale",
    "standing_tackling": "Ayakta müdahale",
    "high_leg": "Yüksek ayak",
    "holding": "Tutma",
    "pushing": "İtme",
    "elbowing": "Dirsek",
    "challenge": "İkili mücadele",
    "dive": "Yapay düşme",
    "handball": "Elle oynama",
    "offence_no_card": "Faul, kart yok",
    "offence_yellow": "Faul, sarı",
    "offence_red": "Faul, kırmızı",
    "-": "(boş)",
}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def vars_offence_severity(event: Mapping[str, Any]) -> str | None:
    """VARS eğitim kuralıyla 4 sınıflı etiketi döndürür; örnek dışlanıyorsa ``None``.

    Kural (sn-mvfoul ``data_loader.label2vectormerge`` ile aynı):
    müdahale türü boşsa dışla; belirsiz/boş faul kararı yalnızca ``dive`` için faul sayılır;
    faulse kart bilgisi boş ya da sınırdaysa dışla (``dive`` hariç, o zaman kart yok).
    """
    label = event["label"]
    action = label.get("action")
    if action is None or action == "handball":
        return None
    offence = label["offence"]
    severity = label.get("severity")
    borderline = severity in (None, "borderline_no_yellow", "borderline_yellow_red")
    if offence == "between" and action != "dive":
        return None
    if offence != "no_offence" and borderline and action != "dive":
        return None
    if offence == "no_offence":
        return "no_offence"
    effective = "no_card" if borderline else severity
    return {
        "no_card": "offence_no_card",
        "yellow": "offence_yellow",
        "red": "offence_red",
    }.get(effective)


def is_tackle(event: Mapping[str, Any]) -> bool:
    return event["label"].get("action") in TACKLE_ACTIONS


def is_handball(event: Mapping[str, Any]) -> bool:
    return bool(event["label"].get("handball"))


def count(events: Iterable[Mapping[str, Any]], key) -> Counter:
    return Counter(key(e) for e in events)


def _pct(n: int, total: int) -> str:
    return f"{100 * n / total:.1f}" if total else "0.0"


def _table(
    title: str,
    classes: Sequence[str],
    by_split: Mapping[str, Counter],
    note: str = "",
) -> list[str]:
    splits = [s for s in SPLIT_ORDER if s in by_split]
    lines = [f"### {title}", ""]
    if note:
        lines += [note, ""]
    head = "| Sınıf | " + " | ".join(f"{s} | %" for s in splits) + " |"
    sep = "|---|" + "---:|---:|" * len(splits)
    lines += [head, sep]
    totals = {s: sum(by_split[s].values()) for s in splits}
    seen = [c for c in classes if any(by_split[s].get(c) for s in splits)]
    extra = sorted({c for s in splits for c in by_split[s]} - set(classes))
    for c in seen + extra:
        cells = " | ".join(
            f"{by_split[s].get(c, 0)} | {_pct(by_split[s].get(c, 0), totals[s])}" for s in splits
        )
        lines.append(f"| {TR.get(c, c)} | {cells} |")
    cells = " | ".join(f"**{totals[s]}** | 100" for s in splits)
    lines += [f"| **Toplam** | {cells} |", ""]
    return lines


def _imbalance(counter: Counter) -> str:
    vals = [v for v in counter.values() if v]
    return f"{max(vals) / min(vals):.1f}" if len(vals) > 1 else "-"


def build_report(events_by_split: Mapping[str, list[Mapping[str, Any]]]) -> str:
    """Bölümlere göre olaylardan Markdown rapor üretir."""
    e = events_by_split
    off = {s: count(v, lambda x: x["label"]["offence"]) for s, v in e.items()}
    sev = {s: count(v, lambda x: x["label"].get("severity", "-")) for s, v in e.items()}
    act = {s: count(v, lambda x: x["label"].get("action", "-")) for s, v in e.items()}
    views = {s: count(v, lambda x: f"{len(x['views'])} açı") for s, v in e.items()}
    vars_ = {
        s: count([x for x in v if vars_offence_severity(x)], vars_offence_severity)
        for s, v in e.items()
    }
    vars_act = {
        s: count(
            [x for x in v if vars_offence_severity(x)], lambda x: x["label"].get("action", "-")
        )
        for s, v in e.items()
    }
    tackle = {s: [x for x in v if is_tackle(x)] for s, v in e.items()}
    tackle_off = {s: count(v, lambda x: x["label"]["offence"]) for s, v in tackle.items()}
    tackle_vars = {
        s: count([x for x in v if vars_offence_severity(x)], vars_offence_severity)
        for s, v in tackle.items()
    }
    hand = {s: count(v, lambda x: "evet" if is_handball(x) else "hayır") for s, v in e.items()}

    tr_ = sum(vars_.get("train", Counter()).values())
    total_train = len(e.get("train", []))
    lines = [
        "# MVFoul sınıf dağılımı",
        "",
        "Bu rapor `python -m faul_analizi.data.dagilim` ile üretilir; yalnızca sayılar içerir.",
        "Kaynak: SoccerNet-MVFoul (224p), ortak olay şemasına dönüştürülmüş hâli.",
        "",
        "## Öne çıkanlar",
        "",
        f"- Eğitimde faul / faul değil oranı yaklaşık "
        f"{_imbalance(Counter({k: off['train'][k] for k in ('offence', 'no_offence')}))} : 1. "
        'Model "faul" demeye yatkın olacaktır; sınıf ağırlığı veya dengeli örnekleme gerekir.'
        if "train" in off
        else "",
        f"- VARS kuralıyla eğitimde kullanılabilen örnek: {tr_} / {total_train} "
        f"(%{_pct(tr_, total_train)}). Belirsiz, boş ve sınırda kartlı örnekler dışarıda kalır.",
        f"- 4 sınıflı VARS etiketinde en büyük / en küçük sınıf oranı (eğitim): "
        f"{_imbalance(vars_.get('train', Counter()))}.",
        f"- Kayarak müdahale: eğitimde {act.get('train', Counter()).get('tackling', 0)}, "
        f"ayakta müdahale: {act.get('train', Counter()).get('standing_tackling', 0)} pozisyon.",
        f"- Elle oynama: eğitimde {hand.get('train', Counter()).get('evet', 0)} pozisyon; "
        "ayrı bir model için çok az; kural tabanlı ya da yalnızca değerlendirme "
        "amaçlı kullanılmalı.",
        "",
        "## Tüm veri",
        "",
    ]
    lines += _table("Faul kararı", OFFENCE_CLASSES, off)
    lines += _table("Kart / sertlik", SEVERITY_CLASSES, sev)
    lines += _table("Müdahale türü", ACTION_CLASSES, act)
    lines += _table("Açı sayısı", ["2 açı", "3 açı", "4 açı"], views)
    lines += ["## VARS eğitim etiketi", ""]
    lines += _table(
        "Faul + kart (4 sınıf)",
        VARS_CLASSES,
        vars_,
        "sn-mvfoul `data_loader` kuralı uygulanmış hâli (temel modelin gördüğü veri).",
    )
    lines += _table("Müdahale türü (VARS kuralı sonrası)", VARS_ACTIONS, vars_act)
    lines += ["## Alt kümeler", ""]
    lines += _table(
        "Müdahale alt kümesi: faul kararı",
        OFFENCE_CLASSES,
        tackle_off,
        "Kayarak + ayakta müdahale. Dosya: `alt_kumeler/mudahale_<bölüm>.jsonl`.",
    )
    lines += _table("Müdahale alt kümesi: VARS etiketi", VARS_CLASSES, tackle_vars)
    lines += _table(
        "Elle oynama",
        ["evet", "hayır"],
        hand,
        "Dosya: `alt_kumeler/elle_oynama_<bölüm>.jsonl`.",
    )
    return "\n".join(line for line in lines if line is not None) + "\n"


def ek_olaylar_oku(paths: Sequence[Path]) -> dict[str, list[dict[str, Any]]]:
    """Ek olay dosyalarını bölümlere ayırır; ``independent`` ve MVFoul kaynaklıları atar."""
    out: dict[str, list[dict[str, Any]]] = {}
    for path in paths:
        if not Path(path).exists():
            continue
        for ev in read_jsonl(Path(path)):
            split = ev.get("split")
            if split in SPLIT_ORDER and ev.get("source") != "mvfoul":
                out.setdefault(split, []).append(ev)
    return out


def _yan_yana(
    title: str,
    classes: Sequence[str],
    once: Mapping[str, Counter],
    ek: Mapping[str, Counter],
) -> list[str]:
    splits = [s for s in SPLIT_ORDER if s in once or s in ek]
    lines = [f"### {title}", ""]
    lines.append("| Sınıf | " + " | ".join(f"{s}: MVFoul | +ek | toplam" for s in splits) + " |")
    lines.append("|---|" + "---:|---:|---:|" * len(splits))
    allc = [c for c in classes] + sorted(
        {c for d in (once, ek) for s in splits for c in d.get(s, {})} - set(classes)
    )
    for c in allc:
        vals = [(once.get(s, Counter()).get(c, 0), ek.get(s, Counter()).get(c, 0)) for s in splits]
        if not any(a or b for a, b in vals):
            continue
        cells = " | ".join(f"{a} | {b} | {a + b}" for a, b in vals)
        lines.append(f"| {TR.get(c, c)} | {cells} |")
    tot = [
        (sum(once.get(s, Counter()).values()), sum(ek.get(s, Counter()).values())) for s in splits
    ]
    lines.append(
        "| **Toplam** | " + " | ".join(f"**{a}** | **{b}** | **{a + b}**" for a, b in tot) + " |"
    )
    return lines + [""]


def build_ek_report(
    mvfoul: Mapping[str, list[Mapping[str, Any]]], ek: Mapping[str, list[Mapping[str, Any]]]
) -> str:
    """ "MVFoul + ek" bölümü: eklemeden önceki ve sonraki sayılar yan yana."""

    def say(e, key, only_vars=False):
        return {
            s: count([x for x in v if not only_vars or vars_offence_severity(x)], key)
            for s, v in e.items()
        }

    def off(x):
        return x["label"]["offence"]

    def act(x):
        return x["label"].get("action", "-")

    n_ek = sum(len(v) for v in ek.values())
    lines = [
        "## MVFoul + ek veri",
        "",
        f"Ek olay sayısı (bağımsız test hariç): {n_ek}. Kaynak: `labels/ek_olaylar.jsonl`.",
        "",
    ]
    lines += _yan_yana("Faul kararı", OFFENCE_CLASSES, say(mvfoul, off), say(ek, off))
    lines += _yan_yana(
        "VARS eğitim etiketi (4 sınıf)",
        VARS_CLASSES,
        say(mvfoul, vars_offence_severity, True),
        say(ek, vars_offence_severity, True),
    )
    lines += _yan_yana("Müdahale türü", ACTION_CLASSES, say(mvfoul, act), say(ek, act))
    return "\n".join(lines) + "\n"


def write_subsets(
    events_by_split: Mapping[str, list[Mapping[str, Any]]], out_dir: Path
) -> dict[str, int]:
    """Müdahale ve elle oynama alt kümelerini yazar; dosya başına satır sayısını döndürür."""
    written = {}
    for split, events in events_by_split.items():
        for name, pred in (("mudahale", is_tackle), ("elle_oynama", is_handball)):
            path = out_dir / f"{name}_{split}.jsonl"
            written[path.name] = write_jsonl([x for x in events if pred(x)], path)
    return written


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="MVFoul sınıf dağılımı ve alt kümeler")
    p.add_argument("--in-dir", type=Path, default=Path("data/processed/mvfoul"))
    p.add_argument("--rapor", type=Path, default=Path("docs/sinif-dagilimi.md"))
    p.add_argument("--alt-kume-dir", type=Path, default=None)
    p.add_argument(
        "--ek",
        type=Path,
        action="append",
        default=[],
        help="Ek olay dosyası (ör. labels/ek_olaylar.jsonl); birden çok verilebilir",
    )
    args = p.parse_args(argv)

    events_by_split = {}
    for split in SPLIT_ORDER:
        path = args.in_dir / f"{split}.jsonl"
        if path.exists():
            events_by_split[split] = read_jsonl(path)
    if not events_by_split:
        print(
            f"{args.in_dir} altında JSONL bulunamadı. Önce convert_mvfoul çalıştırın.",
            file=sys.stderr,
        )
        return 1

    args.rapor.parent.mkdir(parents=True, exist_ok=True)
    rapor = build_report(events_by_split)
    if args.ek:
        ek = ek_olaylar_oku(args.ek)
        rapor += "\n" + build_ek_report(events_by_split, ek)
        print(f"Ek olay: {sum(len(v) for v in ek.values())}")
    args.rapor.write_text(rapor, encoding="utf-8", newline="\n")
    print(f"Rapor: {args.rapor}")
    sub_dir = args.alt_kume_dir or (args.in_dir / "alt_kumeler")
    for name, n in write_subsets(events_by_split, sub_dir).items():
        print(f"{name}: {n}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
