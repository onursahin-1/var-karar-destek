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
