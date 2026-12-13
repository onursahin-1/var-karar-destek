"""Aday listesindeki bir satırın klibini keser (#42).

Kullanım::

    python scripts/klip_kes.py --aday labels/adaylar/kirmizi_kart.csv --satir 12
    python scripts/klip_kes.py --aday labels/adaylar/kirmizi_kart.csv --satir 12 --tekrar --indir

``--satir``: CSV'deki veri satırı, 1'den başlar (başlık sayılmaz; tablo programında
görünen satır numarasının bir eksiği). Çıktı:
``data/soccernet_v2/<maç>/<yarı>_<dk-sn>_aci1.mp4`` (damga −3 / +2 sn). ``--tekrar`` ile
tekrar görüntüleri ``_aci2``, ``_aci3`` olarak eklenir (her biri en fazla ``--tekrar-sn``
saniye, varsayılan 15); inceleme aracında tek dosya açınca diğer açılar da açılır.

Maç videosu ``data/SoccerNet/<maç>/<yarı>_720p.mkv`` (yoksa ``_224p.mkv``) aranır.
``--indir`` yalnızca bu maçın bu yarısını indirir; Hugging Face'te
``SoccerNet/SoccerNet_raw_HQ`` erişim onayı ve ``hf auth login`` gerekir.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from faul_analizi.data import soccernet_v2 as sn


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Aday satırından klip keser")
    p.add_argument("--aday", type=Path, required=True, help="labels/adaylar/<konu>.csv")
    p.add_argument("--satir", type=int, required=True, help="1'den başlayan veri satırı")
    p.add_argument("--veri", type=Path, default=Path(os.environ.get("DATA_DIR", "data")))
    p.add_argument("--once", type=float, default=3.0, help="damgadan önce (sn)")
    p.add_argument("--sonra", type=float, default=2.0, help="damgadan sonra (sn)")
    p.add_argument("--tekrar", action="store_true", help="tekrar görüntülerini de kes")
    p.add_argument(
        "--tekrar-sn",
        type=float,
        default=sn.TEKRAR_EN_UZUN_MS / 1000,
        help="her tekrar parçasından en fazla kaç sn kesilsin (varsayılan 15)",
    )
    p.add_argument("--indir", action="store_true", help="maç videosu yoksa indir")
    p.add_argument("--cozunurluk", default="720p", choices=["720p", "224p"])
    args = p.parse_args(argv)

    from dotenv import load_dotenv

    load_dotenv()  # HF_TOKEN (.env)
    rows = sn.csv_oku(args.aday)
    if not 1 <= args.satir <= len(rows):
        print(f"Satır 1 ile {len(rows)} arasında olmalı.", file=sys.stderr)
        return 1
    row = rows[args.satir - 1]
    print(f"{row['mac']} | {row['yari']}. yarı {row['zaman']} | {row['etiket']}")
    if row.get("mvfoul_yakin") == "evet":
        print("Uyarı: bu pozisyon MVFoul'da zaten var (±10 sn); eklemeyin.")
    if row.get("vurus_ms") and row["vurus_ms"] == row["konum_ms"]:
        print("Uyarı: faul anı bulunamadı, zaman vuruş anı. --once ile daha geriden kesin.")
    if row.get("mvfoul_split") == "test":
        print("Not: maç MVFoul'da test bölümünde; inceleme aracı klibi teste koyar.")
    try:
        yazilan = sn.satir_kes(
            row,
            args.veri,
            once_ms=int(args.once * 1000),
            sonra_ms=int(args.sonra * 1000),
            tekrar=args.tekrar,
            tekrar_en_uzun_ms=int(args.tekrar_sn * 1000),
            indir=args.indir,
            cozunurluk=args.cozunurluk,
        )
    except (FileNotFoundError, ValueError) as e:
        print(e, file=sys.stderr)
        return 1
    except PermissionError as e:
        print(
            "Hugging Face video indirmeyi reddetti. SoccerNet/SoccerNet_raw_HQ sayfasından "
            "erişim iste (https://huggingface.co/datasets/SoccerNet/SoccerNet_raw_HQ), "
            "onaylanınca .env'deki HF_TOKEN ya da `hf auth login` ile tekrar dene.\n"
            f"Ayrıntı: {e}",
            file=sys.stderr,
        )
        return 1
    for y in yazilan:
        print(f"Yazıldı: {y}")
    if args.tekrar and len(yazilan) == 1:
        print("Bu damga için bilinen tekrar görüntüsü yok.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
