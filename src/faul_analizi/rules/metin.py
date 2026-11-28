"""Kural metnini madde düzeyinde parçalara bölme (#17).

Kaynak metin (IFAB Oyun Kuralları / TFF yayını) telif hakkı nedeniyle depoya girmez.
PDF veya düz metin yerelde ``data/kurallar/`` altında durur; bu modül onu okuyup
``RuleChunk`` parçalarına böler ve JSONL olarak (yine yerelde) kaydeder.

Kullanım::

    python -m faul_analizi.rules.metin --girdi data/kurallar/oyun_kurallari.pdf \\
        --kaynak IFAB --kural 12 --cikti data/kurallar/parcalar.jsonl

Bölme kuralları (sezgisel, metin düzenine göre ayarlanabilir):

- PDF'te sayfa başlığı (``… Oyun Kuralları 2026/27 | Kural 12 | Faul ve …``) varsa her
  sayfanın kuralı başlıktan okunur; başlıkta kural numarası olmayan sayfalar
  (değişiklik özeti, VAR protokolü) alınmaz. Başlıksız düz metinde ``Kural 12`` /
  ``Kural 12 – Başlık`` satırı yeni kuralı başlatır (``Kural 12.4 ve …`` gibi cümle
  içi atıflar başlatmaz). ``--kural`` verilirse yalnızca o kural alınır.
- ``1. Direkt serbest vuruş`` gibi kısa, numaralı satırlar bölüm başlığıdır.
- Bölüm metni cümle / madde işareti sınırlarından en fazla ``max_kelime`` kelimelik
  parçalara bölünür; her parça başlık yolunu (``Kural 12 › 4. Disiplin …``) taşır.
- Tek başına sayfa numaraları atılır, bozuk "fi"/"fl" bağ harfleri onarılır.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Iterable
from pathlib import Path

from faul_analizi.rules.retrieval import RuleChunk

# Yalnızca başlık satırı: "Kural 12" veya "Kural 12 – Faul ve ..."; "Kural 12.4 ve VAR ..."
# ya da "Kural 12'yi ..." gibi cümle içi atıflar kural başlatmaz.
KURAL_RE = re.compile(r"^\s*(?:KURAL|Kural|LAW|Law)\s+(\d{1,2})\s*(?:[-–—:]\s*(.{0,70}))?$")
BOLUM_RE = re.compile(r"^\s*(\d{1,2})\.\s+(\S.{0,80})$")
# PDF sayfa başlığı: "113Oyun Kuralları 202 6/2 7 | Kural 12 | Faul ve Fena Hareketler"
SAYFA_BASLIGI_RE = re.compile(r"^\s*\d{0,3}\s*(?:Oyun Kurallar[ıi]|Laws of the Game)\b.*\|")
SAYFA_KURAL_RE = re.compile(r"\|\s*(?:Kural|Law)\s+(\d{1,2})\s*\|")
SAYFA_AYRACI = "\f"
CUMLE_RE = re.compile(r"(?<=[.!?;:])\s+(?=[\"“(]?[A-ZÇĞİÖŞÜ0-9•])|\s*•\s*")
# TFF PDF'inde "fi" bağ harfi U+FFFD + "i" olarak çıkıyor ("\ufffdiziksel"), bu yüzden "f".
BAGLAR = {"\ufb01": "fi", "\ufb02": "fl", "\ufb00": "ff", "\ufffd": "f"}


def metni_oku(path: Path) -> str:
    """PDF (``pypdf`` gerekir) veya düz metin dosyasını okur.

    PDF sayfaları ``\\f`` ile ayrılır (sayfa başlığından kural numarası okunur). PDF'ten
    bozuk çıkan "fi"/"fl" bağ harfleri onarılır (TFF PDF'inde "fi" U+FFFD olarak çıkıyor).
    """
    path = Path(path)
    if path.suffix.lower() == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as exc:  # pragma: no cover - ortam bağımlı
            raise SystemExit("PDF okumak için: pip install -e .[kural]") from exc
        text = SAYFA_AYRACI.join(page.extract_text() or "" for page in PdfReader(str(path)).pages)
    else:
        text = path.read_text(encoding="utf-8")
    for k, v in BAGLAR.items():
        text = text.replace(k, v)
    return text


def _birlestir(satirlar: Iterable[str]) -> str:
    """Satırları tek metne birleştirir; satır sonu tirelerini onarır."""
    out: list[str] = []
    for s in satirlar:
        s = s.strip()
        if not s:
            continue
        if out and out[-1].endswith("-") and s[:1].islower():
            out[-1] = out[-1][:-1] + s
        else:
            out.append(s)
    return re.sub(r"\s+", " ", " ".join(out)).strip()


def _paketle(metin: str, max_kelime: int) -> list[str]:
    """Metni cümle / madde işareti sınırlarından en fazla ``max_kelime`` kelimelik
    parçalara toplar; tek başına sınırı aşan cümle kelime sayısına göre bölünür."""
    birimler: list[str] = []
    for c in CUMLE_RE.split(metin):
        kelimeler = c.split()
        for i in range(0, len(kelimeler), max_kelime):
            if kelimeler[i : i + max_kelime]:
                birimler.append(" ".join(kelimeler[i : i + max_kelime]))
    parcalar, buf, n = [], [], 0
    for b in birimler:
        k = len(b.split())
        if buf and n + k > max_kelime:
            parcalar.append(" ".join(buf))
            buf, n = [], 0
        buf.append(b)
        n += k
    if buf:
        parcalar.append(" ".join(buf))
    return parcalar


def _baslik_mi(satir: str) -> re.Match[str] | None:
    m = BOLUM_RE.match(satir)
    if not m:
        return None
    baslik = m.group(2).strip()
    # Cümle gibi biten (nokta, virgül, iki nokta) uzun satırlar madde metnidir, başlık değil
    if baslik.endswith((".", ",", ";", ":")) or len(baslik.split()) > 8:
        return None
    return m


def _gurultu_mu(satir: str) -> bool:
    """Sayfa numarası gibi tek başına sayı olan satırlar."""
    return bool(re.fullmatch(r"\s*\d{1,3}\s*", satir))


def parcala(
    metin: str,
    kaynak: str,
    kural: int | None = None,
    max_kelime: int = 120,
) -> list[RuleChunk]:
    """Metni kural › bölüm › cümle grubu düzeyinde ``RuleChunk`` listesine böler.

    Metinde "Oyun Kuralları … | Kural N | …" sayfa başlıkları varsa (TFF/IFAB PDF'i)
    her sayfanın kuralı başlıktan okunur ve başlıklar atılır; başlığında kural numarası
    olmayan sayfalar (değişiklik özeti, VAR protokolü, sözlük) dışarıda kalır. Sayfa
    başlığı yoksa (düz metin) ``Kural N`` başlık satırları kullanılır.
    """
    sayfalar = metin.split(SAYFA_AYRACI)
    baslik_kipi = any(SAYFA_BASLIGI_RE.match(x) for x in metin.splitlines())
    bloklar: list[tuple[str, str, list[str]]] = []  # (kural, bölüm, satırlar)
    aktif_kural, aktif_bolum, satirlar = "", "", []

    def kapat():
        if satirlar and aktif_kural and (kural is None or aktif_kural == f"Kural {kural}"):
            bloklar.append((aktif_kural, aktif_bolum, list(satirlar)))
        satirlar.clear()

    for sayfa in sayfalar:
        satir_listesi = sayfa.splitlines()
        if baslik_kipi:
            no = None
            for satir in satir_listesi:
                if SAYFA_BASLIGI_RE.match(satir):
                    m = SAYFA_KURAL_RE.search(satir)
                    no = f"Kural {int(m.group(1))}" if m else ""
                    break
            if no is not None and no != aktif_kural:
                kapat()
                aktif_kural, aktif_bolum = no, ""
        for satir in satir_listesi:
            if baslik_kipi and SAYFA_BASLIGI_RE.match(satir):
                continue
            if _gurultu_mu(satir):
                continue
            if not baslik_kipi:
                m = KURAL_RE.match(satir)
                if m:
                    kapat()
                    aktif_kural, aktif_bolum = f"Kural {int(m.group(1))}", ""
                    continue
            b = _baslik_mi(satir)
            if b and aktif_kural:
                kapat()
                aktif_bolum = f"{b.group(1)}. {b.group(2).strip()}"
                continue
            satirlar.append(satir)
    kapat()

    # Aynı (kural, bölüm) birden çok sayfaya yayılmışsa birleştir
    birlesik: dict[tuple[str, str], list[str]] = {}
    for k, bolum, sat in bloklar:
        birlesik.setdefault((k, bolum), []).extend(sat)

    parcalar: list[RuleChunk] = []
    for (k, bolum), sat in birlesik.items():
        madde = " › ".join(x for x in (k, bolum) if x)
        kimlik_kok = re.sub(r"\W+", "-", f"{kaynak}-{k}-{bolum.split('.')[0]}").strip("-")
        govde = _birlestir(sat)
        if not bolum and len(govde.split()) < 8:
            continue  # kural kapak sayfasındaki başlık kırıntıları ("Kural", "Faul ve" …)
        for n, metin_parca in enumerate(_paketle(govde, max_kelime), 1):
            parcalar.append(RuleChunk(f"{kimlik_kok}-p{n}", kaynak, madde, metin_parca))
    return parcalar


def kaydet(parcalar: list[RuleChunk], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for c in parcalar:
            f.write(json.dumps(c.__dict__, ensure_ascii=False) + "\n")


def yukle(path: Path) -> list[RuleChunk]:
    with Path(path).open(encoding="utf-8") as f:
        return [RuleChunk(**json.loads(line)) for line in f if line.strip()]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Kural metnini madde parçalarına böler")
    p.add_argument("--girdi", type=Path, required=True, help=".pdf veya .txt")
    p.add_argument("--kaynak", default="IFAB", help="ör. IFAB, TFF")
    p.add_argument("--kural", type=int, default=None, help="yalnızca bu kural (ör. 12)")
    p.add_argument("--max-kelime", type=int, default=120)
    p.add_argument("--cikti", type=Path, default=Path("data/kurallar/parcalar.jsonl"))
    args = p.parse_args(argv)

    parcalar = parcala(metni_oku(args.girdi), args.kaynak, args.kural, args.max_kelime)
    if not parcalar:
        print("Hiç parça çıkmadı: kural başlıklarını bulamadım.", file=sys.stderr)
        return 1
    kaydet(parcalar, args.cikti)
    maddeler = sorted({c.article for c in parcalar})
    print(f"{len(parcalar)} parça, {len(maddeler)} madde → {args.cikti}")
    for m in maddeler:
        print(f"  {m}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
