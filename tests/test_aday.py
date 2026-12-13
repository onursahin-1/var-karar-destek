import csv
import json

from faul_analizi.app import aday

MAC = "italy_serie-a/2015-2016/2015-09-20 - 16-00 Genoa 0 - 2 Juventus"


def damga(zaman, etiket, takim, ms):
    return {"gameTime": zaman, "label": etiket, "team": takim, "position": str(ms)}


ANN = [
    damga("2 - 04:09", "Foul", "home", 249664),
    damga("2 - 04:12", "Yellow card", "home", 252262),
    damga("2 - 13:32", "Foul", "home", 812414),
    damga("2 - 14:46", "Yellow card", "away", 886771),  # öbür takım
    damga("2 - 20:00", "Foul", "away", 1_200_000),
    damga("2 - 20:20", "Foul", "away", 1_220_000),
    damga("2 - 20:30", "Red card", "away", 1_230_000),  # sonraki faulün kartı
    damga("1 - 04:12", "Yellow card", "home", 252262),  # öbür yarı
]


def test_hakem_karti_ayni_takim_60_sn():
    assert aday.hakem_karti(ANN, 2, 249664, "home") == "yellow"


def test_hakem_karti_obur_takim_sayilmaz():
    assert aday.hakem_karti(ANN, 2, 812414, "home") == "no_card"


def test_hakem_karti_aradaki_faul_karti_alir():
    assert aday.hakem_karti(ANN, 2, 1_200_000, "away") == "no_card"
    assert aday.hakem_karti(ANN, 2, 1_220_000, "away") == "red"


def test_hakem_karti_obur_yari_sayilmaz():
    # 2. yarıdaki 14:46 sarı kartı 1. yarıdaki bir faule bağlanmamalı
    assert aday.hakem_karti(ANN, 1, 886000, "away") == "no_card"


def yaz_aday(path, satirlar):
    alanlar = [
        "mac",
        "yari",
        "zaman",
        "etiket",
        "mvfoul_split",
        "mvfoul_yakin",
        "konum_ms",
        "gorunurluk",
        "takim",
        "tekrarlar",
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=alanlar)
        w.writeheader()
        for s in satirlar:
            w.writerow({k: s.get(k, "") for k in alanlar})


def test_aday_listesi_yalnizca_kesilmis_klipler(tmp_path):
    veri = tmp_path / "data"
    (veri / "SoccerNet" / MAC).mkdir(parents=True)
    (veri / "SoccerNet" / MAC / "Labels-v2.json").write_text(
        json.dumps({"annotations": ANN}), encoding="utf-8"
    )
    klip = veri / "soccernet_v2" / MAC / "2_04-09_aci1.mp4"
    klip.parent.mkdir(parents=True)
    klip.write_bytes(b"")
    csv_yol = tmp_path / "faul.csv"
    yaz_aday(
        csv_yol,
        [
            {
                "mac": MAC,
                "yari": "2",
                "zaman": "00:29",
                "etiket": "Foul",
                "konum_ms": "29682",
                "takim": "home",
            },  # klibi yok
            {
                "mac": MAC,
                "yari": "2",
                "zaman": "04:09",
                "etiket": "Foul",
                "konum_ms": "249664",
                "takim": "home",
            },
        ],
    )
    out = aday.aday_listesi(csv_yol, veri)
    assert [a.satir for a in out] == [2]
    a = out[0]
    assert a.siddet == "yellow"
    assert a.source_info == {
        "match": "Genoa 0 - 2 Juventus",
        "competition": "Serie A 2015-2016",
        "date": "2015-09-20",
        "minute": "2. yarı 04:09",
    }
    assert "faul.csv satır 2" in a.not_metni("faul")
    anahtar = aday.klip_anahtari(a, veri)
    assert anahtar == f"soccernet_v2/{MAC}/2_04-09_aci1.mp4"
    assert anahtar in aday.kaydedilmis_klipler([{"views": [{"path": anahtar}]}])


def test_kart_adayinda_siddet_damgadan(tmp_path):
    veri = tmp_path / "data"
    klip = veri / "soccernet_v2" / MAC / "1_10-00_aci1.mp4"
    klip.parent.mkdir(parents=True)
    klip.write_bytes(b"")
    csv_yol = tmp_path / "kirmizi_kart.csv"
    yaz_aday(
        csv_yol,
        [
            {
                "mac": MAC,
                "yari": "1",
                "zaman": "10:00",
                "etiket": "Yellow->red card",
                "konum_ms": "600000",
            }
        ],
    )
    assert aday.aday_listesi(csv_yol, veri)[0].siddet == "yellow"  # ikinci sarı: faul sarı
