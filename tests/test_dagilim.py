"""Sınıf dağılımı ve alt küme testleri (sentetik olaylar)."""

from __future__ import annotations

import json

import pytest

from faul_analizi.data.dagilim import (
    build_report,
    is_handball,
    is_tackle,
    main,
    vars_offence_severity,
)


def _ev(i=0, split="train", offence="offence", action="tackling", severity="yellow", **label):
    lab = {"offence": offence}
    if action is not None:
        lab["action"] = action
    if severity is not None:
        lab["severity"] = severity
    lab.update(label)
    return {
        "event_id": f"mvfoul_{split}_{i}",
        "group_id": f"g{i}",
        "source": "mvfoul",
        "split": split,
        "views": [{"view_id": 0, "path": "a.mp4"}, {"view_id": 1, "path": "b.mp4"}],
        "label": lab,
    }


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({"offence": "no_offence", "severity": "none"}, "no_offence"),
        ({"severity": "no_card"}, "offence_no_card"),
        ({"severity": "yellow"}, "offence_yellow"),
        ({"severity": "red"}, "offence_red"),
        ({"severity": "borderline_no_yellow"}, None),
        ({"severity": "borderline_yellow_red"}, None),
        ({"severity": None}, None),
        ({"offence": "between", "severity": "yellow"}, None),
        ({"action": None}, None),
        # dive istisnası: belirsiz faul sayılır, sınırda kart "kart yok" olur
        ({"offence": "between", "action": "dive", "severity": None}, "offence_no_card"),
        ({"offence": "between", "action": "dive", "severity": "yellow"}, "offence_yellow"),
        ({"action": "dive", "severity": "borderline_no_yellow"}, "offence_no_card"),
    ],
)
def test_vars_rule(kwargs, expected):
    assert vars_offence_severity(_ev(**kwargs)) == expected


def test_subset_predicates():
    assert is_tackle(_ev(action="tackling"))
    assert is_tackle(_ev(action="standing_tackling"))
    assert not is_tackle(_ev(action="holding"))
    assert is_handball(_ev(handball=True))
    assert not is_handball(_ev(handball=False))
    assert not is_handball(_ev())


def test_report_contains_tables():
    events = {
        "train": [
            _ev(0),
            _ev(1, offence="no_offence", severity="none"),
            _ev(2, action="holding"),
            _ev(3, handball=True),
        ],
        "val": [_ev(0, "val")],
    }
    rep = build_report(events)
    assert "# MVFoul sınıf dağılımı" in rep
    assert "| Kayarak müdahale |" in rep
    assert "Faul + kart (4 sınıf)" in rep
    assert "| **Toplam** | **4** | 100 | **1** | 100 |" in rep


def test_cli_writes_report_and_subsets(tmp_path, capsys):
    in_dir = tmp_path / "mvfoul"
    in_dir.mkdir()
    rows = [_ev(0), _ev(1, action="holding", handball=True), _ev(2, action="standing_tackling")]
    (in_dir / "train.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
    )
    rapor = tmp_path / "rapor.md"
    assert main(["--in-dir", str(in_dir), "--rapor", str(rapor)]) == 0
    assert rapor.exists()
    sub = in_dir / "alt_kumeler"
    assert len((sub / "mudahale_train.jsonl").read_text().splitlines()) == 2
    assert len((sub / "elle_oynama_train.jsonl").read_text().splitlines()) == 1


def test_cli_missing_input(tmp_path):
    assert main(["--in-dir", str(tmp_path / "yok"), "--rapor", str(tmp_path / "r.md")]) == 1


def test_cli_ek_veri_yan_yana(tmp_path):
    in_dir = tmp_path / "mvfoul"
    in_dir.mkdir()
    rows = [_ev(0), _ev(1, severity="red")]
    (in_dir / "train.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
    )
    ek = [
        {**_ev(10, severity="red"), "source": "soccernet_v2"},
        {**_ev(11, severity="red", split="independent"), "source": "internet"},
        {**_ev(12, severity="red", split="val"), "source": "soccernet_v2"},
    ]
    ek_path = tmp_path / "ek.jsonl"
    ek_path.write_text("".join(json.dumps(r) + "\n" for r in ek), encoding="utf-8")
    rapor = tmp_path / "rapor.md"
    args = ["--in-dir", str(in_dir), "--rapor", str(rapor), "--ek", str(ek_path)]
    assert main(args) == 0
    text = rapor.read_text(encoding="utf-8")
    assert "## MVFoul + ek veri" in text
    assert "Ek olay sayısı (bağımsız test hariç): 2" in text
    bolum = text.split("## MVFoul + ek veri")[1]
    satir = next(s for s in bolum.splitlines() if s.startswith("| Faul, kırmızı |"))
    # train: MVFoul 1 + ek 1 = 2; val: 0 + 1 = 1
    assert "| 1 | 1 | 2 |" in satir and "| 0 | 1 | 1 |" in satir
