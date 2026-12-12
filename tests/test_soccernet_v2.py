"""SoccerNet-v2 aday listeleri ve klip kesme testleri (#42). Sentetik veriyle çalışır."""

from __future__ import annotations

import json

import pytest

from faul_analizi.data import soccernet_v2 as sn

MAC = "england_epl/2015-2016/2015-08-08 - 19-30 Chelsea 2 - 2 Swansea"
MAC2 = "spain_laliga/2016-2017/2016-09-10 - 21-30 Barcelona 1 - 2 Alaves"


def _ann(label, yari, ms, **kw):
    dk, sn_ = divmod(ms // 1000, 60)
    return {"gameTime": f"{yari} - {dk:02d}:{sn_:02d}", "label": label, "position": str(ms), **kw}


def _etiketler():
    return {
        MAC: {
            "annotations": [
                _ann("Foul", 2, 400_000, visibility="visible", team="home"),
                _ann("Red card", 2, 406_077, visibility="visible", team="home"),
                _ann("Penalty", 1, 100_000, visibility="visible", team="away"),
                _ann("Corner", 1, 50_000),
            ]
        },
        MAC2: {"annotations": [_ann("Yellow->red card", 1, 30_000, visibility="not shown")]},
    }


def _kameralar():
    def cam(yari, ms, replay="real-time", link=None):
        a = {"gameTime": f"{yari} - 00:00", "position": str(ms), "replay": replay}
        if link:
            a["link"] = link
        return a

    foul = {"half": "2", "position": "400000", "label": "Foul"}
    return {
        MAC: {
            "annotations": [
                cam(2, 390_000),
                cam(2, 410_000, "replay", foul),
                cam(2, 414_000, "replay", foul),
                cam(2, 420_000),
                cam(2, 900_000, "replay", foul),  # devre sonu özeti: çok geç
            ]
        }
    }


def _mvfoul(root):
    for klasor, actions in {
        "train": {
            "0": {
                "UrlLocal": MAC.replace("/", "\\") + "\\",
                "Clips": [{"Timestamp": 401_000}],
            }
        },
        "test": {"0": {"UrlLocal": MAC2, "Clips": [{"Timestamp": 500_000}]}},
    }.items():
        d = root / klasor
        d.mkdir(parents=True)
        (d / "annotations.json").write_text(json.dumps({"Actions": actions}), encoding="utf-8")


def test_adaylar_konulara_gore_ve_mvfoul_isaretleri(tmp_path):
    _mvfoul(tmp_path)
    dizin = sn.MVFoulDizini(sn.mvfoul_oku(tmp_path))
    assert dizin.split == {MAC: "train", MAC2: "test"}
    kirmizi = sn.adaylar(_etiketler(), "kirmizi_kart", dizin, _kameralar())
    assert [r["etiket"] for r in kirmizi] == ["Red card", "Yellow->red card"]
    r = kirmizi[0]
    assert (r["mac"], r["yari"], r["zaman"]) == (MAC, "2", "06:46")
    assert r["mvfoul_split"] == "train" and r["mvfoul_yakin"] == "evet"  # 401 sn ±10
    # kart damgasından önceki faule bağlı iki tekrar; 900 sn'deki özet alınmaz
    assert r["tekrarlar"] == "410000-414000;414000-420000"
    assert kirmizi[1]["mvfoul_split"] == "test" and kirmizi[1]["mvfoul_yakin"] == "hayır"
    assert [x["etiket"] for x in sn.adaylar(_etiketler(), "elle_oynama")] == ["Penalty"]
    faul = sn.adaylar(_etiketler(), "faul", None, _kameralar())
    assert faul[0]["mvfoul_split"] == "" and faul[0]["tekrarlar"] == "410000-414000;414000-420000"


def _vurus_etiketleri(*anns):
    return {MAC: {"annotations": [{**_ann(e, 1, ms), "team": t} for e, ms, t in anns]}}


def test_vurus_satiri_faul_anini_tasir():
    etiketler = _vurus_etiketleri(
        ("Foul", 300_000, "home"),
        ("Foul", 379_000, "home"),
        ("Yellow card", 400_000, "home"),
        ("Penalty", 425_000, "away"),
        ("Penalty", 450_000, "away"),  # tekrarlanan vuruş, aynı faul
    )
    dizin = sn.MVFoulDizini([sn.MVFoulOlay(MAC, "train", 380_000, 1)])
    rows = sn.adaylar(etiketler, "elle_oynama", dizin)
    assert len(rows) == 1
    r = rows[0]
    assert (r["zaman"], r["konum_ms"], r["vurus_ms"]) == ("06:19", "379000", "425000")
    assert r["etiket"] == "Penalty" and r["takim"] == "away"
    assert r["mvfoul_yakin"] == "evet"


def test_vurus_faulu_bulunamazsa_vurus_ani_kalir():
    # Son faul aynı takımın: bağlanmaz, ama MVFoul yakınlığı geriye doğru aranır.
    etiketler = _vurus_etiketleri(("Foul", 379_000, "away"), ("Direct free-kick", 425_000, "away"))
    dizin = sn.MVFoulDizini([sn.MVFoulOlay(MAC, "train", 379_000, 1)])
    (r,) = sn.adaylar(etiketler, "elle_oynama", dizin)
    assert r["konum_ms"] == r["vurus_ms"] == "425000"
    assert r["mvfoul_yakin"] == "evet"


def test_yari_bilinirse_diger_yari_yakin_sayilmaz():
    d = sn.MVFoulDizini([sn.MVFoulOlay(MAC, "train", 100_000, 1)])
    assert d.yakin_mi(MAC, 1, 105_000)
    assert not d.yakin_mi(MAC, 2, 105_000)
    assert not d.yakin_mi(MAC, 1, 115_000)
    belirsiz = sn.MVFoulDizini([sn.MVFoulOlay(MAC, "train", 100_000, None)])
    assert belirsiz.yakin_mi(MAC, 2, 105_000)


def test_betik_csv_yazar(tmp_path, capsys):
    import importlib.util
    from pathlib import Path

    for mac, data in _etiketler().items():
        (tmp_path / "sn" / mac).mkdir(parents=True)
        (tmp_path / "sn" / mac / "Labels-v2.json").write_text(json.dumps(data), "utf-8")
    spec = importlib.util.spec_from_file_location(
        "adaylar", Path(__file__).parents[1] / "scripts" / "soccernet_v2_adaylar.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    args = ["--etiketler", str(tmp_path / "sn"), "--mvfoul-root", str(tmp_path / "yok")]
    assert mod.main(args + ["--cikti", str(tmp_path / "out")]) == 0
    rows = sn.csv_oku(tmp_path / "out" / "kirmizi_kart.csv")
    assert len(rows) == 2 and list(rows[0]) == sn.SUTUNLAR
    assert (tmp_path / "out" / "faul.csv").exists()
    assert "mvfoul_* boş" in capsys.readouterr().out


def _video(path, saniye=20, fps=25, w=64, h=48):
    av = pytest.importorskip("av")
    import numpy as np

    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), "w") as c:
        s = c.add_stream("libx264", rate=fps)
        s.width, s.height, s.pix_fmt = w, h, "yuv420p"
        for i in range(saniye * fps):
            img = np.full((h, w, 3), i % 256, np.uint8)
            for pkt in s.encode(av.VideoFrame.from_ndarray(img, "rgb24")):
                c.mux(pkt)
        for pkt in s.encode():
            c.mux(pkt)


def test_klip_kes_ve_tekrar(tmp_path):
    av = pytest.importorskip("av")
    _video(tmp_path / "SoccerNet" / MAC / "2_224p.mkv")
    row = {"mac": MAC, "yari": "2", "konum_ms": "10000", "tekrarlar": "14000-16000;16000-30000"}
    yazilan = sn.satir_kes(row, tmp_path, tekrar=True, tekrar_en_uzun_ms=3000)
    klasor = tmp_path / "soccernet_v2" / MAC
    assert yazilan == [klasor / f"2_00-10_aci{i}.mp4" for i in (1, 2, 3)]
    with av.open(str(yazilan[0])) as c:
        n = sum(1 for _ in c.decode(video=0))
    assert 120 <= n <= 126  # 5 sn × 25 fps
    with av.open(str(yazilan[2])) as c:
        n3 = sum(1 for _ in c.decode(video=0))
    assert 70 <= n3 <= 76  # 16–19 sn (en fazla 3 sn)


def test_klip_kes_betigi_tekrar_suresini_iletir(tmp_path, monkeypatch):
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "klip_kes", Path(__file__).parents[1] / "scripts" / "klip_kes.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    aday = tmp_path / "aday.csv"
    sn.csv_yaz([{"mac": MAC, "yari": "2", "zaman": "06:46", "konum_ms": "406077"}], aday)
    alinan = []
    monkeypatch.setattr(sn, "satir_kes", lambda row, veri, **kw: alinan.append(kw) or [])
    temel = ["--aday", str(aday), "--satir", "1", "--veri", str(tmp_path), "--tekrar"]
    assert mod.main(temel) == 0
    assert mod.main(temel + ["--tekrar-sn", "8"]) == 0
    assert [kw["tekrar_en_uzun_ms"] for kw in alinan] == [sn.TEKRAR_EN_UZUN_MS, 8000]
    assert sn.TEKRAR_EN_UZUN_MS == 15_000


def test_klip_kes_video_yoksa_anlasilir_hata(tmp_path):
    row = {"mac": MAC, "yari": "1", "konum_ms": "10000"}
    with pytest.raises(FileNotFoundError, match="--indir"):
        sn.satir_kes(row, tmp_path)
    assert sn.klip_adi(1, 406_077, 1) == "1_06-46_aci1.mp4"


def test_yari_damgalardan_cikarilir():
    olaylar = [
        sn.MVFoulOlay(MAC, "train", 401_000, None),  # 2. yarıdaki faule 1 sn
        sn.MVFoulOlay(MAC, "train", 700_000, None),  # yakında damga yok
    ]
    assert sn.yari_cikar(olaylar, _etiketler()) == 1
    assert [o.yari for o in olaylar] == [2, None]


def test_yakin_mi_geri_pencere_ve_kart_adaylari():
    d = sn.MVFoulDizini([sn.MVFoulOlay(MAC, "train", 100_000, 1)])
    assert not d.yakin_mi(MAC, 1, 140_000)
    assert d.yakin_mi(MAC, 1, 140_000, once_ms=sn.KART_GERI_MS)  # kart 40 sn sonra
    assert not d.yakin_mi(MAC, 1, 80_000, once_ms=sn.KART_GERI_MS)  # sonrası yine ±10 sn
    assert sn.kart_mi("Yellow->red card") and sn.kart_mi("Red card") and not sn.kart_mi("Foul")
