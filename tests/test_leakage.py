import pytest

from faul_analizi.data.leakage import assert_no_leakage, find_group_leakage


def test_no_leakage():
    events = [
        {"group_id": "a", "split": "train"},
        {"group_id": "a", "split": "train"},
        {"group_id": "b", "split": "val"},
    ]
    assert find_group_leakage(events) == {}
    assert_no_leakage(events)


def test_leakage_detected():
    events = [
        {"group_id": "a", "split": "train"},
        {"group_id": "a", "split": "test"},
        {"group_id": "b", "split": "val"},
    ]
    assert find_group_leakage(events) == {"a": {"train", "test"}}
    with pytest.raises(ValueError):
        assert_no_leakage(events)
