"""Kural 12 / TFF metinleri üzerinde madde önerisi (#17).

Hedef (#18): 50 olay–madde çiftinde doğru madde ilk 3 öneride ≥ %80.

Yöntem: BM25 (bağımlılık yok). Türkçe için:

- Büyük/küçük harf Türkçe kurallarıyla (``I → ı``, ``İ → i``) indirgenir, ardından
  aksanlar katlanır (``ş → s`` vb.); PDF'ten bozuk çıkan harfler de böylece eşleşir.
- Kelimeler ilk 5 harfe kırpılır (F5 kök bulma). Türkçe eklemeli bir dil olduğu için
  "müdahale", "müdahalesi", "müdahalede" aynı köke düşer.

Model tahmininden sorgu ``sorgu_metni`` ile üretilir: müdahale türü ve karar
(kart) için elle yazılmış anahtar kelimeler birleştirilir.

Kullanım::

    python -m faul_analizi.rules.retrieval --parcalar data/kurallar/parcalar.jsonl \\
        --tur tackling --karar offence_yellow
    python -m faul_analizi.rules.retrieval --parcalar ... --sorgu "rakibi formasından çekme"
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class RuleChunk:
    """Kural metninden bir parça."""

    chunk_id: str
    source: str  # "IFAB" veya "TFF"
    article: str  # başlık yolu, ör. "Kural 12 › 3. Disiplin yaptırımları"
    text: str


DURAK = set(
    [
        "ve",
        "veya",
        "ile",
        "bir",
        "bu",
        "şu",
        "o",
        "da",
        "de",
        "ki",
        "için",
        "gibi",
        "olan",
        "olarak",
        "ya",
        "ise",
        "ama",
        "fakat",
        "çok",
        "daha",
        "en",
        "her",
        "hiç",
        "ne",
        "mi",
        "mı",
        "mu",
        "mü",
        "değil",
        "kadar",
        "sonra",
        "önce",
        "göre",
        "ancak",
        "eğer",
        "the",
        "of",
        "and",
        "or",
        "a",
        "an",
        "to",
        "in",
    ]
)

# Türkçe çekimler F5 kökte birleşmeyebilir ("tutma" / "tutar"), bu yüzden kısa
# fiillerin metinde geçen biçimleri de eklenir.
ACTION_SORGU = {
    "tackling": "kayarak müdahale rakibe müdahale eder dikkatsiz pervasız aşırı güç",
    "standing_tackling": "rakibe müdahale eder tekme atar çelme takar dikkatsiz pervasız",
    "high_leg": "tehlikeli şekilde oynama tehlikeli oyun ayak yüksek tekme atar",
    "holding": "rakibini tutar tutma tutması formasından çeker",
    "pushing": "rakibini iter itme iterse",
    "elbowing": "dirsek vurur vurma şiddetli hareket rakibe vurur",
    "challenge": "rakibine hücum eder çarpar omuz",
    "dive": "hakemi aldatma girişimi faul yapılmış gibi rol yapma sportmenlik dışı",
    "handball": "elle oynama topa elle dokunma el veya kol",
}
KARAR_SORGU = {
    "no_offence": "",
    "offence_no_card": "direkt serbest vuruş",
    "offence_yellow": "ihtar sarı kart sportmenlik dışı davranış pervasız",
    "offence_red": "oyundan ihraç kırmızı kart ciddi faullü oyun aşırı güç şiddetli hareket",
}


def normalize(text: str) -> str:
    """Türkçe küçük harf + aksan katlama (ı → i dahil)."""
    text = text.replace("I", "ı").replace("İ", "i").lower()
    text = text.replace("ı", "i")
    text = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in text if not unicodedata.combining(ch))


_DURAK_N = {normalize(w) for w in DURAK}


def tokenize(text: str, kok: int = 5) -> list[str]:
    tokens = re.findall(r"[a-z0-9]+", normalize(text))
    return [t[:kok] for t in tokens if len(t) > 1 and t not in _DURAK_N]


class KuralDizini:
    """BM25 dizini. Başlık (madde yolu) metne eklenerek dizinlenir."""

    def __init__(self, chunks: list[RuleChunk], k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks
        self.k1, self.b = k1, b
        self.docs = [Counter(tokenize(f"{c.article} {c.text}")) for c in chunks]
        self.lens = [sum(d.values()) for d in self.docs]
        self.avg = sum(self.lens) / max(len(self.lens), 1)
        df = Counter(t for d in self.docs for t in d)
        n = len(chunks)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def skorlar(self, query: str) -> list[float]:
        q = tokenize(query)
        out = []
        for d, n in zip(self.docs, self.lens, strict=True):
            s = 0.0
            for t in q:
                f = d.get(t, 0)
                if f:
                    s += (
                        self.idf[t]
                        * f
                        * (self.k1 + 1)
                        / (f + self.k1 * (1 - self.b + self.b * n / self.avg))
                    )
            out.append(s)
        return out

    def ara(self, query: str, k: int = 3) -> list[tuple[RuleChunk, float]]:
        """En ilgili ``k`` parçayı (skoruyla) döndürür; aynı maddeden yalnızca en iyisi."""
        sirali = sorted(zip(self.chunks, self.skorlar(query), strict=True), key=lambda x: -x[1])
        out, gorulen = [], set()
        for c, s in sirali:
            if s <= 0 or c.article in gorulen:
                continue
            gorulen.add(c.article)
            out.append((c, s))
            if len(out) == k:
                break
        return out


def top_k(query: str, chunks: list[RuleChunk], k: int = 3) -> list[RuleChunk]:
    """Sorguya en ilgili ``k`` kural parçasını döndürür (farklı maddelerden)."""
    return [c for c, _ in KuralDizini(chunks).ara(query, k)]


def sorgu_metni(tur: str, karar: str, ek: str = "") -> str:
    """Model tahmininden (müdahale türü + karar) arama sorgusu üretir."""
    return " ".join(x for x in (ACTION_SORGU.get(tur, ""), KARAR_SORGU.get(karar, ""), ek) if x)


def oner(dizin: KuralDizini, tahmin: Any, k: int = 3, ek: str = "") -> list[RuleChunk]:
    """``Tahmin`` nesnesi veya ``{"tur", "karar"}`` sözlüğü için madde önerisi.

    Tahmin kapsam dışıysa (elle oynama) ``kural_tur`` "handball" olur; o zaman karar ne
    olursa olsun elle oynama maddeleri önerilir.
    """
    get = tahmin.get if isinstance(tahmin, dict) else lambda a, d=None: getattr(tahmin, a, d)
    tur = get("kural_tur") or get("tur")
    karar = get("karar")
    if tur == "handball":
        return [c for c, _ in dizin.ara(sorgu_metni(tur, "", ek), k)]
    if karar == "no_offence":
        return []
    return [c for c, _ in dizin.ara(sorgu_metni(tur, karar, ek), k)]


def degerlendir(dizin: KuralDizini, ciftler: list[dict[str, Any]], k: int = 3) -> dict[str, Any]:
    """#18 değerlendirmesi: her çiftte beklenen maddelerden biri ilk ``k`` öneride mi.

    Çift: ``{"tur": ..., "karar": ..., "beklenen": ["Kural 12 › 3. ...", ...]}``; isteğe
    bağlı ``"sorgu"`` verilirse tür/karar yerine o kullanılır. Beklenen değer madde
    yolunun başı olabilir (ör. ``"Kural 12 › 3."``).
    """
    isabet, detay = 0, []
    for c in ciftler:
        sorgu = c.get("sorgu") or sorgu_metni(c["tur"], c["karar"])
        bulunan = [ch.article for ch, _ in dizin.ara(sorgu, k)]
        ok = any(b.startswith(e) for b in bulunan for e in c["beklenen"])
        isabet += ok
        detay.append({"sorgu": sorgu, "bulunan": bulunan, "beklenen": c["beklenen"], "ok": ok})
    n = len(ciftler)
    return {"n": n, f"top{k}_isabet": isabet / n if n else 0.0, "detay": detay}


def main(argv: list[str] | None = None) -> int:
    from faul_analizi.rules.metin import yukle

    p = argparse.ArgumentParser(description="Pozisyon için kural maddesi önerisi")
    p.add_argument("--parcalar", type=Path, default=Path("data/kurallar/parcalar.jsonl"))
    p.add_argument("--sorgu", default=None)
    p.add_argument("--tur", default=None, help="ör. tackling")
    p.add_argument("--karar", default=None, help="ör. offence_yellow")
    p.add_argument("--ciftler", type=Path, default=None, help="#18 değerlendirme seti (JSONL)")
    p.add_argument("-k", type=int, default=3)
    args = p.parse_args(argv)

    dizin = KuralDizini(yukle(args.parcalar))
    if args.ciftler:
        with args.ciftler.open(encoding="utf-8") as f:
            ciftler = [json.loads(line) for line in f if line.strip()]
        r = degerlendir(dizin, ciftler, args.k)
        print(f"{r['n']} çift, ilk {args.k} isabet: %{100 * r[f'top{args.k}_isabet']:.1f}")
        for d in r["detay"]:
            if not d["ok"]:
                print(f"  ✗ {d['sorgu'][:60]} → {d['bulunan']}")
        return 0
    sorgu = args.sorgu or sorgu_metni(args.tur or "", args.karar or "")
    if not sorgu:
        p.error("--sorgu veya --tur/--karar gerekli")
    for i, (c, s) in enumerate(dizin.ara(sorgu, args.k), 1):
        print(f"{i}. [{s:.2f}] {c.article}\n   {c.text[:200]}…")
    return 0


if __name__ == "__main__":
    sys.exit(main())
