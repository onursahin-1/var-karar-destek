"""SoccerNet-v2 aday listeleri: konu başına ``labels/adaylar/<konu>.csv`` (#42).

Konular: ``kirmizi_kart`` (Red card, Yellow->red card), ``elle_oynama`` (Penalty,
Direct free-kick; elle oynama olanlar ayıklanır), ``faul`` (Foul; itme, yüksek ayak ve
kendini atma ayıklanır). Listelerde video yok, yalnızca maç, yarı ve zaman var.

Sütunlar: ``mac, yari, zaman, etiket, mvfoul_split, mvfoul_yakin, konum_ms, gorunurluk,
takim, tekrarlar``. ``mvfoul_yakin = evet`` olan satırlar MVFoul'da zaten var (aynı maçta
±10 sn), atlanır. ``tekrarlar``: damgaya bağlı tekrar görüntülerinin ``baş-son`` ms
aralıkları (``Labels-cameras.json``'dan); ``klip_kes.py --tekrar`` bunları ikinci, üçüncü
açı olarak keser. ``elle_oynama`` listesinde zaman, vuruşa yol açan faulün anıdır; vuruş anı
``vurus_ms`` ek sütunundadır.

Kullanım::

    python scripts/soccernet_v2_adaylar.py --indir          # etiketleri indirir, listeleri yazar
    python scripts/soccernet_v2_adaylar.py --mvfoul-root data/SoccerNet/mvfouls

Etiketler herkese açık ``SoccerNet/SN-Labels`` deposundan ``data/SoccerNet/`` altına iner
(video inmez). MVFoul ek açıklamaları yoksa ``mvfoul_*`` sütunları boş kalır.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

from faul_analizi.data import soccernet_v2 as sn


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="SoccerNet-v2 aday listeleri")
    veri = Path(os.environ.get("DATA_DIR", "data"))
    p.add_argument("--etiketler", type=Path, default=veri / "SoccerNet", help="maç klasörleri")
    p.add_argument("--mvfoul-root", type=Path, default=veri / "SoccerNet" / "mvfouls")
    p.add_argument("--cikti", type=Path, default=Path("labels/adaylar"))
    p.add_argument("--konular", nargs="+", default=list(sn.KONULAR), choices=list(sn.KONULAR))
    p.add_argument("--yakin-sn", type=float, default=10.0)
    p.add_argument("--indir", action="store_true", help="eksik etiket dosyalarını indir")
    args = p.parse_args(argv)

    from dotenv import load_dotenv

    load_dotenv()  # HF_TOKEN
    if args.indir:
        print(f"Etiketler indiriliyor → {args.etiketler}")
        sn.etiketleri_indir(args.etiketler, ("Labels-v2.json", "Labels-cameras.json"))
    dosyalar = sn.etiket_dosyalari(args.etiketler)
    if not dosyalar:
        print(f"{args.etiketler} altında Labels-v2.json yok. --indir ekleyin.", file=sys.stderr)
        return 1
    etiketler = {m: json.loads(f.read_text(encoding="utf-8")) for m, f in dosyalar.items()}
    kameralar = {
        m: json.loads(f.read_text(encoding="utf-8"))
        for m, f in sn.etiket_dosyalari(args.etiketler, "Labels-cameras.json").items()
    }

    mvfoul = None
    olaylar = sn.mvfoul_oku(args.mvfoul_root)
    if olaylar:
        cikarilan = sn.yari_cikar(olaylar, etiketler)
        mvfoul = sn.MVFoulDizini(olaylar, int(args.yakin_sn * 1000))
        yarili = sum(o.yari is not None for o in olaylar)
        print(
            f"MVFoul: {len(olaylar)} olay, {len(mvfoul.split)} maç; yarısı bilinen olay: "
            f"{yarili} (damgalardan çıkarılan: {cikarilan}). Bilinmeyenlerde iki yarıya da "
            "bakılır."
        )
    else:
        print(f"MVFoul ek açıklamaları bulunamadı ({args.mvfoul_root}); mvfoul_* boş kalacak.")

    print(f"{len(etiketler)} maç, {len(kameralar)} kamera etiketi dosyası")
    for konu in args.konular:
        rows = sn.adaylar(etiketler, konu, mvfoul, kameralar)
        path = args.cikti / f"{konu}.csv"
        sn.csv_yaz(rows, path)
        yakin = Counter(r["mvfoul_yakin"] for r in rows)
        tekrarli = sum(bool(r["tekrarlar"]) for r in rows)
        print(
            f"{path}: {len(rows)} satır | MVFoul'a yakın: {yakin.get('evet', 0)} | "
            f"tekrarı bilinen: {tekrarli}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
