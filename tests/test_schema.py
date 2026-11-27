from faul_analizi.data.schema import is_valid, validate_event


def _event(**overrides):
    ev = {
        "event_id": "train_0001",
        "group_id": "match_12_action_3",
        "source": "mvfoul",
        "split": "train",
        "views": [
            {"view_id": 0, "path": "mvfoul/train/action_0/clip_0.mp4", "contact_frame": 75},
            {"view_id": 1, "path": "mvfoul/train/action_0/clip_1.mp4"},
        ],
        "label": {"offence": "offence", "action": "tackling", "severity": "yellow"},
    }
    ev.update(overrides)
    return ev


def test_valid_event():
    assert validate_event(_event()) == []


def test_missing_group_id():
    ev = _event()
    del ev["group_id"]
    assert not is_valid(ev)


def test_too_many_views():
    views = [{"view_id": i, "path": f"c{i}.mp4"} for i in range(5)]
    assert not is_valid(_event(views=views))


def test_bad_label():
    assert not is_valid(_event(label={"offence": "maybe"}))
