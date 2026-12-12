"""#39 ek olaylar, #40 dengeli örnekleme ve kırmızı kart raporu."""

from __future__ import annotations

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from faul_analizi.data import video_dataset as vd  # noqa: E402
from faul_analizi.evaluation.sinif import sinif_raporu  # noqa: E402
from faul_analizi.training.train import make_sampler  # noqa: E402


def _ev(i, split="train", source="internet", severity="yellow", views=None):
    return {
        "event_id": f"{source}_{i}",
        "group_id": f"g{i}",
        "source": source,
        "split": split,
        "views": views
        if views is not None
        else [{"view_id": 0, "path": f"e/{i}.mp4", "contact_frame": 50, "fps": 50}],
        "label": {"offence": "offence", "action": "tackling", "severity": severity},
    }


def _write(path, events):
    path.write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")


def test_read_extra_events_filtreler(tmp_path):
    p = tmp_path / "ek.jsonl"
    _write(
        p,
        [
            _ev(0),
            _ev(1, split="independent"),
            _ev(2, source="mvfoul"),
            _ev(3, views=[{"view_id": 0, "path": "a.mp4"}]),  # temas karesi yok
            _ev(4, split="val"),
        ],
    )
    tr = vd.read_extra_events([p, tmp_path / "yok.jsonl"], "train")
    assert [e["event_id"] for e in tr] == ["internet_0"]
    assert tr[0]["_ek"] is True
    assert [e["event_id"] for e in vd.read_extra_events([p], "val")] == ["internet_4"]
    assert vd.read_extra_events([p], "independent") == []


def test_extra_clip_kare_hizina_gore_pencere(tmp_path):
    _write(tmp_path / "m.jsonl", [])
    calls = []

    def window_reader(path, start, end):
        calls.append((start, end))
        return torch.zeros(end - start, 40, 60, 3, dtype=torch.uint8)

    ds = vd.MVFoulClips(
        tmp_path / "m.jsonl",
        tmp_path,
        train=False,
        size=32,
        window_reader=window_reader,
        extra_events=vd.read_extra_events([_write_ret(tmp_path)], "train"),
    )
    assert len(ds) == 1 and ds.extra_count() == 1
    x = ds[0]
    # 50 fps'te ±0,48 sn → ±24 kare, temas karesi 50
    assert calls == [(26, 74)]
    assert x["clips"].shape == (4, 3, 16, 32, 32)
    assert x["mask"].tolist() == [True, False, False, False]


def _write_ret(tmp_path):
    p = tmp_path / "ek.jsonl"
    _write(p, [_ev(0)])
    return p


def test_dengeli_ornekleyici_az_sinifi_cogaltir(tmp_path):
    events = [_ev(i, source="mvfoul") for i in range(90)]
    events += [_ev(100 + i, source="mvfoul", severity="red") for i in range(10)]
    _write(tmp_path / "m.jsonl", events)
    ds = vd.MVFoulClips(tmp_path / "m.jsonl", tmp_path, train=True, reader=lambda p: None)
    assert make_sampler(ds, "none") is None
    s = make_sampler(ds, "balanced", power=1.0, seed=0)
    secilen = [ds.items[i][1] for i in s]
    red = vd.VARS_CLASSES.index("offence_red")
    assert np.mean(np.array(secilen) == red) > 0.3  # tam dengede ~%50 (2 sınıf var)
    with pytest.raises(ValueError):
        make_sampler(ds, "bilinmeyen")


def test_sinif_raporu():
    y = [3, 3, 0, 0, 1, 3]
    p = [3, 0, 0, 3, 1, 3]
    r = sinif_raporu(y, p, 3, n_resamples=200)
    assert r["n"] == 3 and r["tahmin_edilen"] == 3
    assert r["duyarlilik"] == pytest.approx(2 / 3, abs=1e-4)
    assert r["kesinlik"] == pytest.approx(2 / 3, abs=1e-4)
    lo, hi = r["duyarlilik_ci95"]
    assert 0 <= lo <= hi <= 1
    bos = sinif_raporu([0, 1], [0, 1], 3)
    assert bos["n"] == 0 and bos["duyarlilik"] is None and bos["kesinlik"] is None


def test_erken_dur():
    from faul_analizi.training.train import erken_dur

    assert not erken_dur(10, 5, None) and not erken_dur(10, 5, 0)
    assert not erken_dur(9, 5, 5)
    assert erken_dur(10, 5, 5)
