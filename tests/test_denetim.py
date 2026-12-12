"""Toplu veri denetimi testleri (#6)."""

from __future__ import annotations

import json
from pathlib import Path

from faul_analizi.data import denetim

KOK = Path(__file__).resolve().parents[1]


def _ev(eid, split, group, path=None, source="mvfoul"):
    return {
        "schema_version": "0.3.0",
        "event_id": eid,
        "group_id": group,
        "source": source,
        "split": split,
        "views": [{"view_id": 0, "path": path or f"v/{eid}.mp4"}],
        "label": {"offence": "offence", "action": "tackling", "severity": "yellow"},
    }


def _yaz(path: Path, events) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")
    return path


def test_temiz_veri_gecer(tmp_path):
    a = _yaz(tmp_path / "train.jsonl", [_ev("a", "train", "g1"), _ev("b", "train", "g1")])
    b = _yaz(tmp_path / "test.jsonl", [_ev("c", "test", "g2")])
    s = denetim.denetle([a, b])
    assert s.basarili, dict(s.hatalar)
    assert s.toplam == s.gecerli == 3
    assert "GEÇTİ" in denetim.rapor(s)


def test_hatalar_yakalanir(tmp_path):
    train = [
        _ev("a", "train", "g1", path="ortak.mp4"),
        _ev("a", "train", "g9"),  # tekrar eden event_id
        _ev("x", "val", "g8"),  # train dosyasında val
    ]
    bozuk = _ev("y", "train", "g7")
    del bozuk["group_id"]
    t = _yaz(tmp_path / "train.jsonl", train)
    t.write_text(t.read_text() + json.dumps(bozuk) + "\n{bozuk json\n", encoding="utf-8")
    test = _yaz(tmp_path / "test.jsonl", [_ev("b", "test", "g1", path="ortak.mp4")])
    bag = _yaz(
        tmp_path / "labels" / "internet.jsonl",
        [_ev("i1", "independent", "g1", source="internet"), _ev("i2", "independent", "z")],
    )
    s = denetim.denetle([t, test, bag])
    assert not s.basarili
    for tur in ("json", "şema", "tekrar", "bölüm", "sızıntı (maç)", "sızıntı (video)"):
        assert s.hatalar[tur], tur
    assert len(s.hatalar["bağımsız set"]) == 2  # g1 modelde var + MVFoul kaynağı
    assert "HATA VAR" in denetim.rapor(s)


def test_eksik_video_ve_surum_uyarisi(tmp_path):
    (tmp_path / "data" / "v").mkdir(parents=True)
    (tmp_path / "data" / "v" / "a.mp4").write_bytes(b"")
    ev = _ev("b", "train", "g1")
    ev["schema_version"] = "0.2.0"
    f = _yaz(tmp_path / "train.jsonl", [_ev("a", "train", "g1"), ev])
    s = denetim.denetle([f], data_dir=tmp_path / "data")
    assert s.basarili
    assert s.uyarilar["eksik video"] == ["v/b.mp4"]
    assert s.uyarilar["sürüm"]


def test_depodaki_etiketler_gecerli():
    """labels/ altındaki gerçek etiket dosyaları her PR'da denetlenir."""
    paths = sorted((KOK / "labels").glob("*.jsonl"))
    assert paths
    s = denetim.denetle(paths)
    assert s.basarili, dict(s.hatalar)
    # ek_olaylar.jsonl eğitime de girer (SoccerNet-v2 olayı maçının MVFoul bölümüne gider)
    assert set(s.bolumler) <= {"independent", "train", "val", "test"}


def test_cli(tmp_path):
    f = _yaz(tmp_path / "val.jsonl", [_ev("a", "val", "g1")])
    out = tmp_path / "rapor.md"
    assert denetim.main(["--girdi", str(f), "--rapor", str(out)]) == 0
    assert "Veri denetimi" in out.read_text(encoding="utf-8")


def test_ek_olaylar_egitim_icerebilir(tmp_path):
    """Uygulamayla eklenen veri (labels/ek_olaylar.jsonl) eğitime girebilir."""
    ek = _yaz(
        tmp_path / "labels" / "ek_olaylar.jsonl",
        [
            _ev("e1", "train", "mvfoul_game_x", source="soccernet_v2"),
            _ev("e2", "independent", "tff", source="internet"),
        ],
    )
    s = denetim.denetle([ek])
    assert s.basarili, dict(s.hatalar)


def test_diger_etiket_dosyasi_yalnizca_bagimsiz(tmp_path):
    diger = _yaz(tmp_path / "labels" / "baska.jsonl", [_ev("e1", "train", "g1", source="internet")])
    assert "bölüm" in denetim.denetle([diger]).hatalar


def test_ek_olay_mvfoul_ile_ayni_mac_farkli_bolum_sizinti(tmp_path):
    test = _yaz(tmp_path / "test.jsonl", [_ev("m1", "test", "mvfoul_game_x")])
    ek = _yaz(
        tmp_path / "labels" / "ek_olaylar.jsonl",
        [_ev("e1", "train", "mvfoul_game_x", source="soccernet_v2")],
    )
    assert "sızıntı (maç)" in denetim.denetle([test, ek]).hatalar


def _mvfoul(root: Path, split_klasor: str, url: str, timestamp_ms: int, game_time: str = ""):
    d = root / split_klasor
    d.mkdir(parents=True, exist_ok=True)
    action = {"UrlLocal": url, "Clips": [{"Timestamp": timestamp_ms}]}
    if game_time:
        action["gameTime"] = game_time
    (d / "annotations.json").write_text(json.dumps({"Actions": {"0": action}}), encoding="utf-8")


MAC = "england_epl/2014-2015/2015-02-21 - 18-00 Chelsea 1 - 1 Burnley"


def _sn(eid, klip, split="train"):
    ev = _ev(eid, split, "mvfoul_game_x", path=f"soccernet_v2/{MAC}/{klip}", source="soccernet_v2")
    return ev


def test_klip_konumu():
    assert denetim.klip_konumu(f"soccernet_v2/{MAC}/2_13-10_aci1.mp4") == (MAC, 2, 790_000)
    assert denetim.klip_konumu("internet/x.mp4") is None


def test_mvfoul_kopyasi_ve_bolum(tmp_path):
    mv = tmp_path / "mvfouls"
    _mvfoul(mv, "test", MAC.replace("/", "\\"), 795_000, "2 - 13:15")
    ek = _yaz(
        tmp_path / "labels" / "ek_olaylar.jsonl",
        [_sn("k", "2_13-10_aci1.mp4", "test"), _sn("b", "1_40-00_aci1.mp4", "train")],
    )
    s = denetim.denetle([ek], mvfoul_root=mv)
    assert len(s.hatalar["kopya"]) == 1  # 2. yarı 13:10, MVFoul 13:15
    assert len(s.hatalar["bölüm (MVFoul)"]) == 1  # maç MVFoul'da test, olay train


def test_kopya_yoksa_gecer_ve_mvfoul_yoksa_uyari(tmp_path):
    mv = tmp_path / "mvfouls"
    _mvfoul(mv, "train", MAC, 795_000, "1 - 13:15")
    ek = _yaz(tmp_path / "labels" / "ek_olaylar.jsonl", [_sn("a", "2_13-10_aci1.mp4")])
    assert denetim.denetle([ek], mvfoul_root=mv).basarili  # farklı yarı
    s = denetim.denetle([ek], mvfoul_root=tmp_path / "yok")
    assert s.basarili and "kopya denetimi" in s.uyarilar


def test_ek_olaylar_arasinda_olasi_kopya(tmp_path):
    ek = _yaz(
        tmp_path / "labels" / "ek_olaylar.jsonl",
        [_sn("a", "1_10-00_aci1.mp4"), _sn("b", "1_10-05_aci1.mp4")],
    )
    assert "olası kopya" in denetim.denetle([ek]).uyarilar


def _aday_csv(d: Path, satirlar):
    from faul_analizi.data import soccernet_v2 as sn

    d.mkdir(parents=True, exist_ok=True)
    rows = [
        {"mac": MAC, "yari": y, "zaman": "", "etiket": e, "konum_ms": str(ms)}
        for y, ms, e in satirlar
    ]
    sn.csv_yaz(rows, d / "aday.csv")
    return d


def test_kart_damgasinda_geri_pencere(tmp_path):
    """Kart damgası faulden sonra verilir: MVFoul faulü 14,6 sn önceyse kopya (#63 review)."""
    mv = tmp_path / "mvfouls"
    _mvfoul(mv, "train", MAC, 600_000 - 14_600, "1 - 09:45")
    kart = _sn("k", "1_10-00_aci1.mp4")
    ek = _yaz(tmp_path / "labels" / "ek_olaylar.jsonl", [kart])
    adaylar = _aday_csv(tmp_path / "adaylar", [("1", 600_000, "Red card")])
    assert "kopya" in denetim.denetle([ek], mvfoul_root=mv, aday_dir=adaylar).hatalar
    # aynı zaman ama kart olmayan faul damgası: ±10 sn dışında, kopya değil
    faul = _aday_csv(tmp_path / "faul", [("1", 600_000, "Foul")])
    assert denetim.denetle([ek], mvfoul_root=mv, aday_dir=faul).basarili
    # aday listesi yoksa kart, şiddetten anlaşılır
    kart["label"]["severity"] = "red"
    ek = _yaz(tmp_path / "labels" / "ek_olaylar.jsonl", [kart])
    assert "kopya" in denetim.denetle([ek], mvfoul_root=mv).hatalar


def test_damganin_kesin_zamani_aday_listesinden(tmp_path):
    """Klip adı 14:56 der, damga 14:56,68: kesin zamanla aday listesiyle aynı sonuç (#63 review)."""
    mv = tmp_path / "mvfouls"
    damga = 896_680
    _mvfoul(mv, "train", MAC, damga - 10_380, "2 - 14:46")  # damgadan 10,38 sn önce: kopya değil
    ek = _yaz(tmp_path / "labels" / "ek_olaylar.jsonl", [_sn("a", "2_14-56_aci1.mp4")])
    adaylar = _aday_csv(tmp_path / "adaylar", [("2", damga, "Foul")])
    assert denetim.denetle([ek], mvfoul_root=mv, aday_dir=adaylar).basarili
    # listede olmayınca addan okunan 14:56,000 ile 9,7 sn kalıyor: temkinli davranıp kopya der
    assert "kopya" in denetim.denetle([ek], mvfoul_root=mv).hatalar
