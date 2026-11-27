"""MVFoul dönüştürücüsü testleri (gerçek veri gerekmez; küçük sentetik örnek)."""

from __future__ import annotations

import json

import pytest

from faul_analizi.data.convert_mvfoul import (
    ConversionError,
    convert_action,
    convert_annotations,
    main,
    summarize,
)
from faul_analizi.data.schema import validate_event


def _clip(split: str, action: int, i: int, cam: str = "Main camera center", speed=1.0):
    return {
        "Url": f"Dataset/{split.capitalize()}/action_{action}/clip_{i}",
        "Camera type": cam,
        "Timestamp": 1000 + i,
        "Replay speed": speed,
    }


def _action(action=0, split="train", n_clips=2, **fields):
    base = {
        "UrlLocal": "england_epl\\2014-2015\\2015-02-21 - 18-00 Chelsea 1 - 1 Burnley",
        "Offence": "Offence",
        "Contact": "With contact",
        "Bodypart": "Under body",
        "Action class": "Tackling",
        "Severity": "3.0",
        "Handball": "No handball",
        "Clips": [_clip(split, action, i) for i in range(n_clips)],
    }
    base.update(fields)
    return base


def _write(root, split, actions):
    d = root / split
    d.mkdir(parents=True)
    data = {"Set": split, "Number of actions": len(actions), "Actions": actions}
    (d / "annotations.json").write_text(json.dumps(data), encoding="utf-8")


def test_basic_mapping():
    ev = convert_action("0", _action(), "train")
    assert validate_event(ev) == []
    assert ev["event_id"] == "mvfoul_train_0"
    assert ev["split"] == "train"
    assert ev["label"] == {
        "offence": "offence",
        "action": "tackling",
        "severity": "yellow",
        "handball": False,
    }
    assert ev["views"][0]["path"] == "SoccerNet/mvfouls/train/action_0/clip_0.mp4"
    assert ev["views"][1]["view_id"] == 1
    assert ev["views"][0]["contact_frame"] == 75
    assert ev["group_id"].startswith("mvfoul_game_england_epl_2014_2015")


@pytest.mark.parametrize(
    ("sev", "expected"),
    [
        ("1.0", "no_card"),
        ("2.0", "borderline_no_yellow"),
        ("4.0", "borderline_yellow_red"),
        ("5.0", "red"),
    ],
)
def test_severity_levels(sev, expected):
    assert convert_action("1", _action(Severity=sev), "train")["label"]["severity"] == expected


def test_no_offence_has_severity_none():
    ev = convert_action("2", _action(Offence="No offence", Severity=""), "train")
    assert ev["label"]["offence"] == "no_offence"
    assert ev["label"]["severity"] == "none"


def test_empty_offence_becomes_between_with_note():
    ev = convert_action("3", _action(Offence="", Severity="", **{"Action class": "Dive"}), "train")
    assert ev["label"]["offence"] == "between"
    assert "severity" not in ev["label"]
    assert ev["label"]["action"] == "dive"
    assert "Offence alanı boş" in ev["notes"]


def test_dont_know_action_is_omitted():
    ev = convert_action("4", _action(**{"Action class": "Dont know"}), "train")
    assert "action" not in ev["label"]


def test_handball_flag_and_valid_split():
    ev = convert_action("5", _action(split="valid", Handball="Handball"), "valid")
    assert ev["label"]["handball"] is True
    assert ev["split"] == "val"
    assert ev["event_id"] == "mvfoul_val_5"
    assert ev["views"][0]["path"].startswith("SoccerNet/mvfouls/valid/")


def test_four_views_kept_five_trimmed():
    assert len(convert_action("6", _action(n_clips=4), "test")["views"]) == 4
    ev = convert_action("7", _action(n_clips=5), "test")
    assert len(ev["views"]) == 4
    assert "ilk 4" in ev["notes"]


def test_unknown_values_raise():
    with pytest.raises(ConversionError):
        convert_action("8", _action(Offence="Maybe"), "train")
    with pytest.raises(ConversionError):
        convert_action("9", _action(**{"Action class": "Headbutt"}), "train")
    with pytest.raises(ConversionError):
        convert_action("10", _action(Clips=[]), "train")


def test_convert_annotations_and_cli(tmp_path, capsys):
    root = tmp_path / "mvfouls"
    _write(root, "train", {str(i): _action(i) for i in range(3)})
    _write(root, "valid", {"0": _action(0, "valid", UrlLocal="other/game")})
    events = convert_annotations(root, "train")
    assert [e["event_id"] for e in events] == [f"mvfoul_train_{i}" for i in range(3)]
    assert summarize(events)["olay"] == 3

    out = tmp_path / "out"
    rc = main(["--mvfoul-root", str(root), "--out-dir", str(out), "--split", "train", "valid"])
    assert rc == 0
    lines = (out / "train.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3
    assert all(validate_event(json.loads(line)) == [] for line in lines)
    assert (out / "val.jsonl").exists()
    assert "ortak maç yok" in capsys.readouterr().out


def test_count_mismatch_raises(tmp_path):
    root = tmp_path / "mvfouls"
    _write(root, "test", {"0": _action(0, "test")})
    data = json.loads((root / "test" / "annotations.json").read_text())
    data["Number of actions"] = 2
    (root / "test" / "annotations.json").write_text(json.dumps(data))
    with pytest.raises(ConversionError):
        convert_annotations(root, "test")
