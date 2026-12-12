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
