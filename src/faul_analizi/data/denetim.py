"""Olay dosyalarının toplu denetimi (#6): şema, kimlik tekrarı, bölüm tutarlılığı, sızıntı.

Kullanım::

    python -m faul_analizi.data.denetim                       # varsayılan dosyalar
    python -m faul_analizi.data.denetim --data-dir data --rapor docs/veri-denetimi.md
    python -m faul_analizi.data.denetim --girdi labels/ek_olaylar.jsonl

Varsayılan girdi: ``data/processed/mvfoul/{train,val,test}.jsonl`` (varsa) ve
``labels/*.jsonl``. Herhangi bir hata varsa çıkış kodu 1'dir; uyarılar kodu değiştirmez.

Denetimler:

1. Her satır geçerli JSON ve şemaya uyuyor mu (``validate_event``).
2. ``event_id`` tüm dosyalarda tekil mi.
3. Dosya adı bölümle uyumlu mu (``train.jsonl`` içinde yalnızca ``split: train``;
   ``labels/`` altında yalnızca ``independent``). İstisna: ``labels/ek_olaylar.jsonl``
   uygulamayla eklenen veridir, her bölümden olay içerebilir (çoğu ``train``).
4. Aynı ``group_id`` (maç) birden fazla bölümde mi (sızıntı).
5. Aynı video yolu birden fazla bölümde mi (sızıntı).
6. Bağımsız test seti (``independent``) MVFoul'dan ayrı mı: kaynağı ``mvfoul`` olamaz,
   ``group_id``'si eğitim/doğrulama/test ile ortak olamaz.
7. ``--data-dir`` verilirse: videolar diskte var mı (uyarı; videolar depoda değildir).
8. ``schema_version`` güncel sürümden farklıysa uyarı.
9. MVFoul ek açıklamaları varsa (``--mvfoul-root``, varsayılan ``data/SoccerNet/mvfouls``)
   SoccerNet-v2 olayları için (#35):
   - **kopya**: aynı maçta, aynı yarıda ±10 sn içinde bir MVFoul olayı varsa hata
     (pozisyon MVFoul'da zaten var). Kart damgaları faulden sonra verildiği için kartlarda
     pencere damgadan 60 sn öncesinden 10 sn sonrasına uzar. Damganın kesin zamanı ve
     etiketi aday listelerinden (``labels/adaylar/*.csv``) okunur; klip adı saniyenin
     küsuratını attığı için listede yoksa 1 sn pay bırakılır, kart olup olmadığına
     ``label.severity == "red"`` ile bakılır;
   - **bölüm**: maç MVFoul'daysa olayın split'i maçın MVFoul bölümüyle aynı olmalı.
   Ek olaylar arasında aynı maç/yarıda ±10 sn yakın iki olay uyarı verir (olası kopya).
   MVFoul yoksa bu denetim atlanır ve uyarı yazılır.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from faul_analizi.data.leakage import find_group_leakage
from faul_analizi.data.schema import SCHEMA_VERSION, SPLITS, validate_event

MODEL_SPLITS = {"train", "val", "test"}
YAKIN_MS = 10_000
#: ``soccernet_v2/<maç>/<yarı>_<dk>-<sn>[_aciN].mp4`` (klip_kes.py adlandırması)
KLIP_RE = re.compile(
    r"^soccernet_v2/(?P<mac>.+)/(?P<yari>[12])_(?P<dk>\d+)-(?P<sn>\d{2})(?:_aci\d+)?\.\w+$"
)
ORNEK_SAYISI = 5


@dataclass
class Sonuc:
    dosyalar: dict[str, int] = field(default_factory=dict)  # dosya -> satır sayısı
    bolumler: Counter = field(default_factory=Counter)
    kaynaklar: Counter = field(default_factory=Counter)
    gecerli: int = 0
    toplam: int = 0
    hatalar: dict[str, list[str]] = field(default_factory=lambda: defaultdict(list))
    uyarilar: dict[str, list[str]] = field(default_factory=lambda: defaultdict(list))

    @property
    def basarili(self) -> bool:
        return not self.hatalar

    def hata(self, tur: str, mesaj: str) -> None:
        self.hatalar[tur].append(mesaj)

    def uyari(self, tur: str, mesaj: str) -> None:
        self.uyarilar[tur].append(mesaj)


EK_OLAYLAR = "ek_olaylar.jsonl"


def _beklenen_bolum(path: Path) -> str | None:
    """``train.jsonl`` → ``train``; ``labels/`` altındaki dosyalar → ``independent``.

    ``labels/ek_olaylar.jsonl`` için beklenen bölüm yoktur (``None``): eklenen veri
    eğitime de girer. Maç sızıntısı denetimi (4) bu dosya için de geçerlidir.
    """
    if path.stem in SPLITS:
        return path.stem
    if path.name == EK_OLAYLAR:
        return None
    if path.parent.name == "labels":
        return "independent"
    return None


def oku(path: Path, sonuc: Sonuc) -> list[dict[str, Any]]:
    events = []
    with Path(path).open(encoding="utf-8") as f:
        for no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                ev = json.loads(line)
            except json.JSONDecodeError as exc:
                sonuc.hata("json", f"{path}:{no}: geçersiz JSON ({exc.msg})")
                continue
            ev["_konum"] = f"{path.name}:{no}"
            events.append(ev)
    sonuc.dosyalar[str(path)] = len(events)
    return events


def klip_konumu(path: str) -> tuple[str, int, int] | None:
    """SoccerNet-v2 klip yolundan ``(maç, yarı, damga_ms)``; uymuyorsa ``None``."""
    m = KLIP_RE.match(path)
    if not m:
        return None
    ms = (int(m["dk"]) * 60 + int(m["sn"])) * 1000
    return m["mac"], int(m["yari"]), ms


def aday_dizini(aday_dir: Path | None) -> dict[tuple[str, int, int], tuple[int, str]]:
    """Aday listeleri: ``(maç, yarı, saniye) -> (damga_ms, SoccerNet etiketi)``.

    Klip adı ``konum_ms // 1000`` saniyesini taşır; kesin zaman ve etiket buradan okunur.
    """
    dizin: dict[tuple[str, int, int], tuple[int, str]] = {}
    if aday_dir is None or not Path(aday_dir).exists():
        return dizin
    import csv

    for path in sorted(Path(aday_dir).glob("*.csv")):
        with path.open(encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                try:
                    ms, yari = int(r["konum_ms"]), int(r["yari"])
                except (KeyError, ValueError):
                    continue
                dizin.setdefault((r["mac"], yari, ms // 1000), (ms, r.get("etiket", "")))
    return dizin


def soccernet_denetle(
    s: Sonuc,
    hepsi: list[dict[str, Any]],
    dizin,
    adaylar: dict[tuple[str, int, int], tuple[int, str]] | None = None,
) -> None:
    """SoccerNet-v2 olaylarında MVFoul kopyası ve bölüm tutarlılığı (#35)."""
    from faul_analizi.data.soccernet_v2 import KART_GERI_MS, kart_mi

    adaylar = adaylar or {}
    goruldu: dict[tuple[str, int], list[tuple[int, str]]] = defaultdict(list)
    for ev in hepsi:
        if ev["source"] != "soccernet_v2" or not ev["views"]:
            continue
        konum = klip_konumu(ev["views"][0]["path"])
        if konum is None:
            s.uyari("klip adı", f"{ev['_konum']}: yol klip_kes.py adlandırmasına uymuyor")
            continue
        mac, yari, ms = konum
        aday = adaylar.get((mac, yari, ms // 1000))
        if aday:
            ms, etiket = aday
            kart, pay = kart_mi(etiket), 0
        else:  # listede yok: ad saniyeyi aşağı yuvarlar, kartı şiddetten anla
            kart, pay = ev["label"].get("severity") == "red", 999
        for onceki_ms, onceki_id in goruldu[(mac, yari)]:
            if abs(onceki_ms - ms) <= YAKIN_MS:
                s.uyari("olası kopya", f"{ev['_konum']}: {onceki_id} ile ±10 sn içinde")
        goruldu[(mac, yari)].append((ms, ev["event_id"]))
        if dizin is None:
            continue
        once = KART_GERI_MS if kart else None
        if dizin.yakin_mi(mac, yari, ms, once) or (
            pay and dizin.yakin_mi(mac, yari, ms + pay, once)
        ):
            pencere = "60 sn önce – 10 sn sonra" if kart else "±10 sn"
            s.hata("kopya", f"{ev['_konum']}: MVFoul'da aynı maçta {pencere} içinde olay var")
        beklenen = dizin.split.get(mac)
        if beklenen and ev["split"] != beklenen:
            s.hata(
                "bölüm (MVFoul)",
                f"{ev['_konum']}: maç MVFoul'da {beklenen} ama split={ev['split']}",
            )


def denetle(
    paths: list[Path],
    data_dir: Path | None = None,
    mvfoul_root: Path | None = None,
    aday_dir: Path | None = None,
) -> Sonuc:
    """Verilen olay dosyalarını denetler."""
    s = Sonuc()
    hepsi: list[dict[str, Any]] = []
    for path in paths:
        beklenen = _beklenen_bolum(Path(path))
        for ev in oku(Path(path), s):
            s.toplam += 1
            konum = ev.pop("_konum")
            hatalar = validate_event(ev)
            if hatalar:
                s.hata("şema", f"{konum} ({ev.get('event_id', '?')}): {hatalar[0]}")
                continue
            s.gecerli += 1
            s.bolumler[ev["split"]] += 1
            s.kaynaklar[ev["source"]] += 1
            if beklenen and ev["split"] != beklenen:
                s.hata("bölüm", f"{konum}: dosya {beklenen} ama split={ev['split']}")
            surum = ev.get("schema_version")
            if surum and surum != SCHEMA_VERSION:
                s.uyari("sürüm", f"{konum}: schema_version {surum} (güncel {SCHEMA_VERSION})")
            ev["_konum"] = konum
            hepsi.append(ev)

    for eid, n in Counter(ev["event_id"] for ev in hepsi).items():
        if n > 1:
            s.hata("tekrar", f"event_id {eid} {n} kez geçiyor")

    for grup, bolumler in find_group_leakage(hepsi).items():
        s.hata("sızıntı (maç)", f"{grup}: {', '.join(sorted(bolumler))}")

    yol_bolum: dict[str, set[str]] = defaultdict(set)
    for ev in hepsi:
        for v in ev["views"]:
            yol_bolum[v["path"]].add(ev["split"])
    for yol, bolumler in yol_bolum.items():
        if len(bolumler) > 1:
            s.hata("sızıntı (video)", f"{yol}: {', '.join(sorted(bolumler))}")

    model_gruplari = {ev["group_id"] for ev in hepsi if ev["split"] in MODEL_SPLITS}
    for ev in hepsi:
        if ev["split"] != "independent":
            continue
        if ev["source"] == "mvfoul":
            s.hata("bağımsız set", f"{ev['_konum']}: bağımsız sette MVFoul kaynağı")
        if ev["group_id"] in model_gruplari:
            s.hata("bağımsız set", f"{ev['_konum']}: group_id {ev['group_id']} modelde de var")

    dizin = None
    if mvfoul_root is not None and Path(mvfoul_root).exists():
        from faul_analizi.data.soccernet_v2 import MVFoulDizini, mvfoul_oku

        dizin = MVFoulDizini(mvfoul_oku(Path(mvfoul_root)), yakin_ms=YAKIN_MS)
        if not dizin.split:
            dizin = None
    if dizin is None and any(ev["source"] == "soccernet_v2" for ev in hepsi):
        s.uyari("kopya denetimi", "MVFoul ek açıklamaları yok; ±10 sn kopya denetimi atlandı")
    soccernet_denetle(s, hepsi, dizin, aday_dizini(aday_dir))

    if data_dir is not None:
        eksik = [
            v["path"] for ev in hepsi for v in ev["views"] if not (data_dir / v["path"]).exists()
        ]
        for yol in eksik:
            s.uyari("eksik video", yol)
    return s


def rapor(s: Sonuc, data_dir: Path | None = None) -> str:
    """Denetim sonucunu Markdown olarak döndürür."""
    satir = ["# Veri denetimi (#6)", ""]
    satir.append(
        "Üretmek için: `python -m faul_analizi.data.denetim --data-dir data "
        "--rapor docs/veri-denetimi.md`"
    )
    satir += ["", f"**Sonuç: {'GEÇTİ' if s.basarili else 'HATA VAR'}**", ""]
    oran = 100 * s.gecerli / s.toplam if s.toplam else 0
    satir.append(f"- Olay: {s.toplam}, şemaya uyan: {s.gecerli} (%{oran:.1f})")
    satir.append("- Bölümler: " + ", ".join(f"{k} {v}" for k, v in sorted(s.bolumler.items())))
    satir.append("- Kaynaklar: " + ", ".join(f"{k} {v}" for k, v in sorted(s.kaynaklar.items())))
    satir += ["", "| Dosya | Olay |", "|---|---|"]
    satir += [f"| `{Path(d).as_posix()}` | {n} |" for d, n in s.dosyalar.items()]
    satir += ["", "## Denetimler", "", "| Denetim | Sonuç |", "|---|---|"]
    turler = [
        ("json", "Geçerli JSON"),
        ("şema", "Şemaya uygunluk"),
        ("tekrar", "Tekil event_id"),
        ("bölüm", "Dosya adı – bölüm uyumu"),
        ("sızıntı (maç)", "Maç (group_id) sızıntısı"),
        ("sızıntı (video)", "Video yolu sızıntısı"),
        ("bağımsız set", "Bağımsız setin ayrılığı"),
        ("kopya", "MVFoul ile kopya (±10 sn; kartta −60 / +10 sn)"),
        ("bölüm (MVFoul)", "SoccerNet-v2 olayının MVFoul bölümü"),
    ]
    for anahtar, ad in turler:
        n = len(s.hatalar.get(anahtar, []))
        satir.append(f"| {ad} | {'✓ 0' if n == 0 else f'✗ {n}'} |")
    if data_dir is not None:
        n = len(s.uyarilar.get("eksik video", []))
        durum = "✓ 0 eksik" if n == 0 else f"⚠ {n} eksik"
        satir.append(f"| Videolar diskte (`{data_dir.as_posix()}`) | {durum} |")
    for baslik, kayit in (("Hatalar", s.hatalar), ("Uyarılar", s.uyarilar)):
        if not kayit:
            continue
        satir += ["", f"## {baslik}", ""]
        for tur, mesajlar in kayit.items():
            satir.append(f"- **{tur}** ({len(mesajlar)})")
            satir += [f"  - {m}" for m in mesajlar[:ORNEK_SAYISI]]
            if len(mesajlar) > ORNEK_SAYISI:
                satir.append(f"  - … ve {len(mesajlar) - ORNEK_SAYISI} tane daha")
    return "\n".join(satir) + "\n"


def varsayilan_girdiler(kok: Path = Path(".")) -> list[Path]:
    mv = kok / "data" / "processed" / "mvfoul"
    paths = [mv / f"{b}.jsonl" for b in ("train", "val", "test") if (mv / f"{b}.jsonl").exists()]
    return paths + sorted((kok / "labels").glob("*.jsonl"))


def main(argv: list[str] | None = None) -> int:
    # Windows konsolu (cp1254) ✓ / ✗ işaretlerini yazamıyor; çıktıyı UTF-8'e çevir
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(description="Olay dosyalarını denetler (şema, sızıntı)")
    p.add_argument("--girdi", type=Path, nargs="+", default=None)
    p.add_argument("--data-dir", type=Path, default=None, help="videoların kökü (isteğe bağlı)")
    p.add_argument("--rapor", type=Path, default=None, help="Markdown raporu yaz")
    p.add_argument(
        "--mvfoul-root",
        type=Path,
        default=Path("data/SoccerNet/mvfouls"),
        help="MVFoul ek açıklamaları (kopya ve bölüm denetimi için; yoksa atlanır)",
    )
    p.add_argument(
        "--aday-dir",
        type=Path,
        default=Path("labels/adaylar"),
        help="aday listeleri (damganın kesin zamanı ve etiketi için)",
    )
    args = p.parse_args(argv)

    paths = args.girdi or varsayilan_girdiler()
    if not paths:
        print("Denetlenecek dosya bulunamadı.", file=sys.stderr)
        return 1
    s = denetle(paths, args.data_dir, args.mvfoul_root, args.aday_dir)
    text = rapor(s, args.data_dir)
    if args.rapor:
        args.rapor.write_text(text, encoding="utf-8")
    print(text)
    return 0 if s.basarili else 1


if __name__ == "__main__":
    sys.exit(main())
