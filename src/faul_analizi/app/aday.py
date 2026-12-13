"""Aday listesinden sırayla etiketleme (Qt'den bağımsız).

``labels/adaylar/<konu>.csv`` satırlarından klibi kesilmiş olanları sırayla verir;
her aday için hakemin kararını (faul verildi, kart) ve maç bilgisini hazırlar.
Böylece klipler ayrı bir tabloda elenip uygulamada yeniden aranmaz: izlenir,
hedef türse etiketlenip kaydedilir, değilse geçilir.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from faul_analizi.data import soccernet_v2 as sn

#: Hakemin kararına bakılan süre: faulden sonra bu kadar içinde gösterilen kart
KART_ILERI_MS = 60_000
#: SoccerNet kart damgası -> şemadaki ``severity`` (ikinci sarıda faulün kendisi sarı)
KART_SIDDET = {"Yellow card": "yellow", "Red card": "red", "Yellow->red card": "yellow"}
LIG_TR = {
    "england_epl": "Premier Lig",
    "spain_laliga": "La Liga",
    "italy_serie-a": "Serie A",
    "germany_bundesliga": "Bundesliga",
    "france_ligue-1": "Ligue 1",
    "europe_uefa-champions-league": "Şampiyonlar Ligi",
}


def hakem_karti(
    annotations: list[dict[str, Any]], yari: int | str, konum_ms: int, takim: str
) -> str:
    """Faulden sonraki 60 sn içinde aynı takıma kart gösterildiyse ``yellow``/``red``.

    Arada aynı takımın başka bir faulü varsa kart o faule aittir: ``no_card``.
    """
    sonra = sorted(
        (int(a["position"]), a["label"])
        for a in annotations
        if str(a.get("gameTime", "")).startswith(f"{yari} ")
        and a.get("team") == takim
        and konum_ms < int(a["position"]) <= konum_ms + KART_ILERI_MS
    )
    for _, etiket in sonra:
        if etiket in KART_SIDDET:
            return KART_SIDDET[etiket]
        if etiket == "Foul":
            break
    return "no_card"


@dataclass
class Aday:
    satir: int  # CSV'de 1'den başlayan veri satırı
    mac: str  # SoccerNet maç yolu
    yari: str
    zaman: str
    etiket: str  # SoccerNet damgası
    klip: Path  # canlı yayın açısı (``_aci1``)
    siddet: str  # hakemin kartından: no_card / yellow / red

    @property
    def source_info(self) -> dict[str, str]:
        lig, sezon, ad = (self.mac.split("/") + ["", "", ""])[:3]
        m = re.match(r"(\d{4}-\d{2}-\d{2}) - \d{2}-\d{2} (.+)", ad)  # "<tarih> - <saat> <maç>"
        tarih, mac = (m.group(1), m.group(2)) if m else ("", ad)
        return {
            "match": mac,
            "competition": f"{LIG_TR.get(lig, lig)} {sezon}".strip(),
            "date": tarih,
            "minute": f"{self.yari}. yarı {self.zaman}",
        }

    def not_metni(self, konu: str) -> str:
        kart = {"no_card": "kart yok", "yellow": "sarı kart", "red": "kırmızı kart"}
        return (
            f"SoccerNet-v2 damgası: {self.etiket}; {konu}.csv satır {self.satir}. "
            f"Hakem kararı: faul, {kart[self.siddet]}."
        )


def aday_listesi(csv_path: Path, data_dir: Path) -> list[Aday]:
    """Aday listesinden klibi diskte olan satırlar (sırası korunur)."""
    data_dir = Path(data_dir)
    etiketler: dict[str, list[dict[str, Any]]] = {}
    out = []
    for i, r in enumerate(sn.csv_oku(Path(csv_path)), 1):
        klip = data_dir / "soccernet_v2" / r["mac"] / sn.klip_adi(r["yari"], int(r["konum_ms"]), 1)
        if not klip.exists():
            continue
        if r["etiket"] in KART_SIDDET:
            siddet = KART_SIDDET[r["etiket"]]
        else:
            if r["mac"] not in etiketler:
                yol = data_dir / "SoccerNet" / r["mac"] / "Labels-v2.json"
                etiketler[r["mac"]] = (
                    json.loads(yol.read_text(encoding="utf-8"))["annotations"]
                    if yol.exists()
                    else []
                )
            siddet = hakem_karti(
                etiketler[r["mac"]], r["yari"], int(r["konum_ms"]), r.get("takim", "")
            )
        out.append(Aday(i, r["mac"], r["yari"], r["zaman"], r["etiket"], klip, siddet))
    return out


def kaydedilmis_klipler(events: list[dict[str, Any]]) -> set[str]:
    """Etiket dosyasında ilk açısı kayıtlı klipler (``soccernet_v2/...`` yolları)."""
    return {str(PurePosixPath(e["views"][0]["path"])) for e in events if e.get("views")}


def klip_anahtari(aday: Aday, data_dir: Path) -> str:
    rel = aday.klip.resolve().relative_to(Path(data_dir).resolve())
    return str(PurePosixPath(*rel.parts))
