import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from faul_analizi.app import olay
from faul_analizi.data.schema import validate_event

NOW = datetime(2026, 11, 27, 15, 0, 0, tzinfo=timezone.utc)


def _draft(tmp_path: Path) -> olay.EventDraft:
    v1 = olay.ViewMarks(path=tmp_path / "data" / "internet" / "gs_fb_67_a.mp4", fps=25)
    v2 = olay.ViewMarks(path=tmp_path / "data" / "internet" / "gs_fb_67_b.mp4", fps=50)
    v1.mark("B", 1000)
    v1.mark("T", 3000)
    v1.mark("S", 4000)
    v2.mark("T", 5200)
    return olay.EventDraft(
        views=[v1, v2],
        offence="offence",
        action="tackling",
        severity="yellow",
        source_info={"match": "Galatasaray - Fenerbahçe", "date": "2026-03-14", "minute": "67"},
        annotator="onur",
    )


def test_ms_frame_roundtrip():
    assert olay.ms_to_frame(3000, 25) == 75
    assert olay.frame_to_ms(75, 25) == 3000


def test_alignment_offsets_and_sync():
    a = olay.ViewMarks(Path("a.mp4"), contact_ms=3000)
    b = olay.ViewMarks(Path("b.mp4"), contact_ms=5200)
    c = olay.ViewMarks(Path("c.mp4"))
    offsets = olay.alignment_offsets([a, b, c])
    assert offsets == [0, 2200, 0]
    # Açı 2 ana açıyken temas anında (5200) diğerleri de temas anında olmalı
    assert olay.synced_positions(5200, 1, offsets) == [3000, 5200, 3000]
    assert olay.synced_positions(100, 1, offsets) == [0, 100, 0]


def test_alignment_without_contact_is_zero():
    assert olay.alignment_offsets([olay.ViewMarks(Path("a.mp4"))]) == [0]


def test_build_event_is_valid_and_portable(tmp_path):
    event = olay.build_event(_draft(tmp_path), tmp_path / "data", now=NOW)
    assert validate_event(event) == []
    assert event["group_id"] == "galatasaray_fenerbahce_2026_03_14"
    assert event["event_id"].startswith("galatasaray_fenerbahce_2026_03_14_67_")
    assert event["split"] == "independent"
    v0, v1 = event["views"]
    assert v0["path"] == "internet/gs_fb_67_a.mp4"  # POSIX ayırıcı, DATA_DIR'e göreli
    assert (v0["start_frame"], v0["contact_frame"], v0["end_frame"]) == (25, 75, 100)
    assert v1["contact_frame"] == 260 and "start_frame" not in v1


def test_path_outside_data_dir_keeps_only_name(tmp_path):
    p = tmp_path / "Users" / "onur" / "Downloads" / "klip.mp4"
    assert olay.relative_video_path(p, tmp_path / "data") == "klip.mp4"


def test_check_draft_reports_missing_fields(tmp_path):
    empty = olay.EventDraft()
    msgs = olay.check_draft(empty)
    assert any("video" in m for m in msgs) and any("Kararı" in m for m in msgs)
    d = _draft(tmp_path)
    d.views[0].start_ms = 5000
    assert any("başlangıç" in m for m in olay.check_draft(d))
    assert olay.check_draft(_draft(tmp_path)) == []


def test_append_and_read_events(tmp_path):
    out = tmp_path / "labels" / "x.jsonl"
    olay.append_event(olay.build_event(_draft(tmp_path), tmp_path / "data", now=NOW), out)
    olay.append_event(olay.build_event(_draft(tmp_path), tmp_path / "data", now=NOW), out)
    events = olay.read_events(out)
    assert len(events) == 2
    assert b"\r\n" not in out.read_bytes()
    assert "Fenerbahçe" in out.read_text(encoding="utf-8")


def test_append_rejects_invalid(tmp_path):
    with pytest.raises(ValueError):
        olay.append_event({"event_id": "x"}, tmp_path / "x.jsonl")


def test_slugify_turkish():
    assert olay.slugify("Beşiktaş - Göztepe İzmir") == "besiktas_goztepe_izmir"


def test_sibling_angles(tmp_path):
    for name in (
        "gs_fb_dk67_aci1_yayin.mp4",
        "gs_fb_dk67_aci2_var.mp4",
        "gs_fb_dk67_aci3_yakin.MP4",
        "gs_fb_dk70_aci1_yayin.mp4",
        "gs_fb_dk67_notlar.md",
    ):
        (tmp_path / name).write_bytes(b"")
    got = [p.name for p in olay.sibling_angles(tmp_path / "gs_fb_dk67_aci2_var.mp4")]
    assert got == [
        "gs_fb_dk67_aci1_yayin.mp4",
        "gs_fb_dk67_aci2_var.mp4",
        "gs_fb_dk67_aci3_yakin.MP4",
    ]
    other = tmp_path / "baska.mp4"
    other.write_bytes(b"")
    assert olay.sibling_angles(other) == [other]


# ---------- veri ekleme (#14) ----------


def _sn_draft(
    data_dir: Path, game: str = "england_epl/2014-2015/2015-02-21 - 18-00 Chelsea 1 - 1 Burnley"
):
    clip = data_dir / olay.SOCCERNET_V2_DIR / game / "1_12-34.mp4"
    v = olay.ViewMarks(path=clip, fps=25)
    v.mark("T", 3000)
    return olay.EventDraft(views=[v], offence="offence", action="high_leg", severity="red")


def test_varsayilan_etiket_dosyasi_ortak():
    assert olay.default_labels_file().as_posix() == "labels/ek_olaylar.jsonl"


def test_elle_oynama_handball_alanini_yazar(tmp_path):
    d = _draft(tmp_path)
    d.action = "handball"
    ev = olay.build_event(d, tmp_path / "data", now=NOW)
    assert ev["label"]["handball"] is True
    assert validate_event(ev) == []
    d.action = "tackling"
    assert "handball" not in olay.build_event(d, tmp_path / "data", now=NOW)["label"]


def test_soccernet_mac_yolu_ve_grup_mvfoul_ile_ayni(tmp_path):
    from faul_analizi.data.convert_mvfoul import _slug

    data = tmp_path / "data"
    d = _sn_draft(data)
    game = olay.soccernet_game(d.views[0].path, data)
    assert game == "england_epl/2014-2015/2015-02-21 - 18-00 Chelsea 1 - 1 Burnley"
    # MVFoul UrlLocal ters bölü işaretli gelir; grup aynı olmalı
    url_local = "england_epl\\2014-2015\\2015-02-21 - 18-00 Chelsea 1 - 1 Burnley"
    assert olay.mvfoul_group_id(game) == f"mvfoul_game_{_slug(url_local)}"
    assert olay.soccernet_game(tmp_path / "baska" / "x.mp4", data) is None


def test_kaynaga_gore_bolum(tmp_path):
    data = tmp_path / "data"
    d = _sn_draft(data)
    grup = olay.mvfoul_group_id(olay.soccernet_game(d.views[0].path, data))
    # TFF / ekip: varsayılan eğitim, istenirse bağımsız test
    assert olay.resolve_source("internet", d.views, data, None) == (None, "train")
    assert olay.resolve_source("team", d.views, data, None, "independent") == (None, "independent")
    # SoccerNet-v2: maç MVFoul'da yoksa eğitim, varsa maçın bölümü
    assert olay.resolve_source("soccernet_v2", d.views, data, {"baska": "val"}) == (grup, "train")
    assert olay.resolve_source("soccernet_v2", d.views, data, {grup: "test"}) == (grup, "test")


def test_soccernet_hatalari(tmp_path):
    data = tmp_path / "data"
    d = _sn_draft(data)
    with pytest.raises(ValueError, match="MVFoul verisi"):
        olay.resolve_source("soccernet_v2", d.views, data, {})
    disarida = [olay.ViewMarks(path=tmp_path / "x.mp4")]
    with pytest.raises(ValueError, match="soccernet_v2"):
        olay.resolve_source("soccernet_v2", disarida, data, {"g": "train"})
    iki_mac = d.views + _sn_draft(data, game="a/b/baska mac").views
    with pytest.raises(ValueError, match="farklı maç"):
        olay.resolve_source("soccernet_v2", iki_mac, data, {"g": "train"})


def test_mvfoul_bolumleri_okunur(tmp_path):
    mv = tmp_path / "mvfoul"
    mv.mkdir()
    (mv / "val.jsonl").write_text(
        json.dumps({"group_id": "mvfoul_game_a", "split": "val"}) + "\n", encoding="utf-8"
    )
    assert olay.load_mvfoul_splits(mv) == {"mvfoul_game_a": "val"}


def test_soccernet_kimligi_klipten_ve_guncelleme(tmp_path):
    data = tmp_path / "data"
    out = tmp_path / "labels" / "ek_olaylar.jsonl"
    d = _sn_draft(data)
    grup, bolum = olay.resolve_source("soccernet_v2", d.views, data, {"x": "train"})
    ev = olay.build_event(d, data, source="soccernet_v2", split=bolum, group_id=grup, now=NOW)
    assert ev["event_id"] == f"{grup}_1_12_34"  # yalnızca klipten
    assert ev["views"][0]["path"].startswith("soccernet_v2/england_epl/")
    assert olay.upsert_event(ev, out) is False  # eklendi
    diger = olay.build_event(_draft(tmp_path), data, now=NOW)
    olay.upsert_event(diger, out)
    d.severity = "yellow"
    ev2 = olay.build_event(d, data, source="soccernet_v2", split=bolum, group_id=grup, now=NOW)
    assert olay.upsert_event(ev2, out) is True  # aynı satır güncellendi
    kayitlar = olay.read_events(out)
    assert [e["event_id"] for e in kayitlar] == [ev["event_id"], diger["event_id"]]
    assert kayitlar[0]["label"]["severity"] == "yellow"


def test_kayitli_olay_taslaga_doner(tmp_path):
    data = tmp_path / "data"
    ev = olay.build_event(_draft(tmp_path), data, now=NOW)
    d = olay.event_to_draft(ev, data)
    assert d.views[0].path == data / "internet" / "gs_fb_67_a.mp4"
    assert d.views[0].contact_ms == 3000 and d.views[1].contact_ms == 5200
    again = olay.build_event(d, data, event_id=ev["event_id"], group_id=ev["group_id"], now=NOW)
    assert again == ev
    assert ev["event_id"] in olay.event_title(ev)


def test_ayni_mac_farkli_bolum_uyarisi(tmp_path):
    a = {"event_id": "a", "group_id": "g", "split": "train"}
    b = {"event_id": "b", "group_id": "g", "split": "independent"}
    assert olay.split_conflict(b, [a]) is not None
    assert olay.split_conflict({**b, "split": "train"}, [a]) is None
    assert olay.split_conflict(a, [a]) is None


def test_ayni_klip_yeniden_isaretlenince_guncellenir(tmp_path):
    """SoccerNet-v2 klibinde T farklı karede işaretlenirse yeni satır açılmaz (#53 review)."""
    data = tmp_path / "data"
    out = tmp_path / "ek.jsonl"
    d = _sn_draft(data)
    grup, bolum = olay.resolve_source("soccernet_v2", d.views, data, {"x": "train"})
    ev1 = olay.build_event(d, data, source="soccernet_v2", split=bolum, group_id=grup, now=NOW)
    d.views[0].mark("T", 9000)
    ev2 = olay.build_event(d, data, source="soccernet_v2", split=bolum, group_id=grup, now=NOW)
    assert ev1["event_id"] == ev2["event_id"]
    olay.upsert_event(ev1, out)
    assert olay.upsert_event(ev2, out) is True
    assert len(olay.read_events(out)) == 1


def test_dort_aci_kaydedilir(tmp_path):
    data = tmp_path / "data"
    d = _sn_draft(data)
    for i in range(3):
        v = olay.ViewMarks(path=d.views[0].path.with_name(f"1_12-34_aci{i + 2}.mp4"), fps=25)
        v.mark("T", 3000)
        d.views.append(v)
    assert olay.MAX_VIEWS == 4
    ev = olay.build_event(d, data, source="soccernet_v2", group_id="g", now=NOW)
    assert len(ev["views"]) == 4
    assert validate_event(ev) == []


def test_ayni_saniyede_iki_internet_pozisyonu_ayri(tmp_path):
    d = _draft(tmp_path)
    ev1 = olay.build_event(d, tmp_path / "data", now=NOW)
    d.views[0].mark("T", 9000)
    ev2 = olay.build_event(d, tmp_path / "data", now=NOW)
    assert ev1["event_id"] != ev2["event_id"]
