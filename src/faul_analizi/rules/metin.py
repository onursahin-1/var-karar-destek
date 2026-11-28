"""Kural metnini madde düzeyinde parçalara bölme (#17).

Kaynak metin (IFAB Oyun Kuralları / TFF yayını) telif hakkı nedeniyle depoya girmez.
PDF veya düz metin yerelde ``data/kurallar/`` altında durur; bu modül onu okuyup
``RuleChunk`` parçalarına böler ve JSONL olarak (yine yerelde) kaydeder.

Kullanım::

    python -m faul_analizi.rules.metin --girdi data/kurallar/oyun_kurallari.pdf \\
        --kaynak IFAB --kural 12 --cikti data/kurallar/parcalar.jsonl

Bölme kuralları (sezgisel, metin düzenine göre ayarlanabilir):

- ``KURAL 12`` / ``Kural 12`` satırı yeni kuralı başlatır; ``--kural`` verilirse
  yalnızca o kuralın metni alınır.
- ``1. Direkt serbest vuruş`` gibi kısa, numaralı satırlar bölüm başlığıdır.
- Bölüm içindeki paragraflar en fazla ``max_kelime`` kelimelik parçalara toplanır;
  her parça başlık yolunu (``Kural 12 › 3. Disiplin …``) taşır.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Iterable
from pathlib import Path

from faul_analizi.rules.retrieval import RuleChunk

KURAL_RE = re.compile(r"^\s*(?:KURAL|Kural|LAW|Law)\s+(\d{1,2})\b\s*[-–:.]?\s*(.*)$")
BOLUM_RE = re.compile(r"^\s*(\d{1,2})\.\s+(\S.{0,80})$")


def metni_oku(path: Path) -> str:
    """PDF (``pypdf`` gerekir) veya düz metin dosyasını okur."""
    path = Path(path)
    if path.suffix.lower() == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as exc:  # pragma: no cover - ortam bağımlı
            raise SystemExit("PDF okumak için: pip install -e .[kural]") from exc
        return "\n".join(page.extract_text() or "" for page in PdfReader(str(path)).pages)
    return path.read_text(encoding="utf-8")


def _paragraflar(satirlar: Iterable[str]) -> list[str]:
    """Boş satırla ayrılan paragrafları birleştirir; satır sonu tirelerini onarır."""
    out, cur = [], []
    for s in satirlar:
        s = s.strip()
        if not s:
            if cur:
                out.append(" ".join(cur))
                cur = []
            continue
        if cur and cur[-1].endswith("-") and s[:1].islower():
            cur[-1] = cur[-1][:-1] + s
        else:
            cur.append(s)
    if cur:
        out.append(" ".join(cur))
    return [re.sub(r"\s+", " ", p) for p in out]


def _baslik_mi(satir: str) -> re.Match[str] | None:
    m = BOLUM_RE.match(satir)
    if not m:
        return None
    baslik = m.group(2).strip()
    # Cümle gibi biten (nokta, virgül, iki nokta) uzun satırlar madde metnidir, başlık değil
    if baslik.endswith((".", ",", ";", ":")) or len(baslik.split()) > 8:
        return None
    return m


def parcala(
    metin: str,
    kaynak: str,
    kural: int | None = None,
    max_kelime: int = 120,
) -> list[RuleChunk]:
    """Metni kural › bölüm › paragraf düzeyinde ``RuleChunk`` listesine böler."""
    bloklar: list[tuple[str, str, list[str]]] = []  # (kural, bölüm, satırlar)
    aktif_kural, aktif_bolum, satirlar = "", "", []

    def kapat():
        if satirlar and (kural is None or aktif_kural == f"Kural {kural}"):
            bloklar.append((aktif_kural, aktif_bolum, list(satirlar)))
        satirlar.clear()

    for satir in metin.splitlines():
        m = KURAL_RE.match(satir)
        if m and len(satir.strip()) <= 80:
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

    parcalar: list[RuleChunk] = []
    sayac: dict[str, int] = {}
    for k, bolum, sat in bloklar:
        madde = " › ".join(x for x in (k, bolum) if x)
        if not madde:
            continue
        kimlik_kok = re.sub(r"\W+", "-", f"{kaynak}-{k}-{bolum.split('.')[0]}").strip("-")
        buf: list[str] = []
        for p in _paragraflar(sat) + [None]:
            if p is not None and len(" ".join(buf + [p]).split()) <= max_kelime:
                buf.append(p)
                continue
            if buf:
                n = sayac.get(kimlik_kok, 0) + 1
                sayac[kimlik_kok] = n
                parcalar.append(RuleChunk(f"{kimlik_kok}-p{n}", kaynak, madde, " ".join(buf)))
            buf = [p] if p is not None else []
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
