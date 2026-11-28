"""VARS hattı testleri. torch yoksa (CI) atlanır; omurga küçük bir sahte modülle değiştirilir."""

from __future__ import annotations

import json

import pytest

torch = pytest.importorskip("torch")

from torch import nn  # noqa: E402

from faul_analizi.data import video_dataset as vd  # noqa: E402
from faul_analizi.models import vars_baseline as vb  # noqa: E402


class TinyBackbone(nn.Module):
    """(N, C, T, H, W) -> (N, 768)."""

    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(3, vb.FEATURE_DIM)

    def forward(self, x):
        return self.proj(x.mean(dim=(2, 3, 4)))


def fake_reader(path):
    return torch.randint(0, 255, (125, 224, 398, 3), dtype=torch.uint8)


def _event(i, n_views=2, offence="offence", severity="yellow", action="tackling", split="train"):
    label = {"offence": offence, "action": action, "severity": severity}
    return {
        "event_id": f"mvfoul_{split}_{i}",
        "group_id": f"g{i}",
        "source": "mvfoul",
        "split": split,
        "views": [{"view_id": v, "path": f"x/action_{i}/clip_{v}.mp4"} for v in range(n_views)],
        "label": label,
    }


def _write(path, events):
    path.write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")


def test_aggregator_respects_mask():
    feats = torch.tensor([[[1.0, 1.0], [100.0, 100.0]]])
    mask = torch.tensor([[True, False]])
    for mode in ("max", "mean"):
        out = vb.ViewAggregator(mode, dim=2)(feats, mask)
        assert torch.allclose(out, torch.tensor([[1.0, 1.0]]))
    agg = vb.ViewAggregator("attention", dim=4)
    out = agg(torch.randn(3, 4, 4), torch.tensor([[True, True, False, False]] * 3))
    assert out.shape == (3, 4)


def test_class_weights_inverse_frequency():
    w = vd.class_weights([300, 100, 0, 600])
    assert w[2] == 0
    assert w[1] > w[0] > w[3]
    assert torch.isclose(w[w > 0].mean(), torch.tensor(1.0))


def test_frame_indices():
    idx = vd.frame_indices(63, 87, 16)
    assert len(idx) == 16 and idx[0] == 63 and idx[-1] == 86


def test_dataset_train_and_eval_shapes(tmp_path):
    events = [
        _event(0, 3),
        _event(1, 2, offence="no_offence", severity="none"),
        _event(2, 4, severity="borderline_no_yellow"),  # VARS kuralı dışı → atlanır
    ]
    _write(tmp_path / "e.jsonl", events)
    tr = vd.MVFoulClips(tmp_path / "e.jsonl", tmp_path, train=True, reader=fake_reader)
    ev = vd.MVFoulClips(tmp_path / "e.jsonl", tmp_path, train=False, reader=fake_reader)
    assert len(tr) == 2
    x = tr[0]
    assert x["clips"].shape == (2, 3, 16, 224, 224)
    assert x["mask"].all()
    y = ev[1]
    assert y["clips"].shape == (4, 3, 16, 224, 224)
    assert y["mask"].tolist() == [True, True, False, False]
    assert y["offence_severity"] == 0  # no_offence
    assert tr.offence_counts() == [1, 0, 1, 0]


def test_model_forward():
    model = vb.VARSModel(TinyBackbone())
    out = model(torch.randn(2, 3, 3, 4, 8, 8), torch.tensor([[1, 1, 0], [1, 1, 1]]).bool())
    assert out["offence_severity"].shape == (2, 4)
    assert out["action"].shape == (2, 8)


def test_train_smoke_end_to_end(tmp_path, monkeypatch):
    from faul_analizi.training import train as tr

    ev_dir = tmp_path / "events"
    ev_dir.mkdir()
    for split in ("train", "val", "test"):
        rows = [
            _event(
                i,
                2,
                split=split,
                offence="no_offence" if i % 2 else "offence",
                severity="none" if i % 2 else "no_card",
            )
            for i in range(4)
        ]
        _write(ev_dir / f"{split}.jsonl", rows)
    monkeypatch.setattr(vd, "default_reader", fake_reader)
    monkeypatch.setattr(vb, "build_backbone", lambda *a, **k: TinyBackbone())

    orig_init = vd.MVFoulClips.__init__

    def init(self, *a, **k):
        k["reader"] = fake_reader
        orig_init(self, *a, **k)

    monkeypatch.setattr(vd.MVFoulClips, "__init__", init)
    cfg = {
        "experiment": "t",
        "data": {"root": str(tmp_path), "events": str(ev_dir), "size": 32, "frames_per_clip": 4},
        "model": {"pooling": "attention", "pretrained": False},
        "train": {
            "epochs": 1,
            "batch_size": 2,
            "lr": 1e-3,
            "weight_decay": 0.0,
            "num_workers": 0,
            "device": "cpu",
        },
        "eval": {"output_dir": str(tmp_path / "out")},
    }
    res = tr.train_one_seed(cfg, 0, tmp_path / "out" / "seed0", smoke=True)
    assert 0.0 <= res["test"]["leaderboard"] <= 1.0
    assert (tmp_path / "out" / "seed0" / "metrics.json").exists()
    assert len(json.loads((tmp_path / "out" / "seed0" / "test_predictions.json").read_text())) == 4


def test_default_reader_reads_real_mp4(tmp_path):
    av = pytest.importorskip("av")
    import numpy as np

    path = tmp_path / "clip.mp4"
    with av.open(str(path), "w") as c:
        s = c.add_stream("libx264", rate=25)
        s.width, s.height, s.pix_fmt = 64, 48, "yuv420p"
        for i in range(10):
            frame = av.VideoFrame.from_ndarray(np.full((48, 64, 3), i * 20, np.uint8), "rgb24")
            for pkt in s.encode(frame):
                c.mux(pkt)
        for pkt in s.encode():
            c.mux(pkt)
    x = vd.default_reader(path)
    assert x.shape == (10, 48, 64, 3)
    assert x.dtype == torch.uint8


def _write_mp4(path, n=40, w=64, h=48, fps=25):
    av = pytest.importorskip("av")
    import numpy as np

    with av.open(str(path), "w") as c:
        s = c.add_stream("libx264", rate=fps)
        s.width, s.height, s.pix_fmt = w, h, "yuv420p"
        for i in range(n):
            img = np.full((h, w, 3), (i * 6) % 256, np.uint8)
            for pkt in s.encode(av.VideoFrame.from_ndarray(img, "rgb24")):
                c.mux(pkt)
        for pkt in s.encode():
            c.mux(pkt)


def test_read_window_returns_requested_frames(tmp_path):
    path = tmp_path / "w.mp4"
    _write_mp4(path, n=80)
    x = vd.read_window(path, 50, 62)
    assert x.shape[0] == 12
    full = vd.default_reader(path)
    assert torch.allclose(x.float().mean(), full[50:62].float().mean(), atol=2.0)
    assert vd.read_window(path, 75, 100).shape[0] == 5  # video sonunda kısalır


def test_preprocess_matches_dataset(tmp_path):
    frames = fake_reader(None)
    idx = vd.frame_indices(63, 87, 16)
    x = vd.preprocess_clip(frames, idx, 224)
    assert x.shape == (3, 16, 224, 224)


def test_predictor_end_to_end(tmp_path):
    from faul_analizi.inference.predictor import Predictor, Tahmin

    paths = []
    for i in range(3):
        p = tmp_path / f"a{i}.mp4"
        _write_mp4(p, n=40)
        paths.append(p)
    pred = Predictor(vb.VARSModel(TinyBackbone()), size=32, threshold=0.99)
    r = pred.predict(paths, contact_frames=20)
    assert isinstance(r, Tahmin)
    assert abs(sum(r.offence_probs.values()) - 1) < 1e-4
    assert len(r.action_probs) == 8
    assert r.inceleme_gerekli  # eşik 0,99, rastgele model emin değil
    assert set(r.sureler) == {"okuma", "onisleme", "model", "toplam"}
    text = r.ozet()
    assert "Öneri:" in text and "Temas anı: 00:00.80" in text
    with pytest.raises(ValueError):
        pred.predict(paths * 2)


def test_predictor_from_checkpoint(tmp_path, monkeypatch):
    from faul_analizi.inference.predictor import Predictor

    monkeypatch.setattr(vb, "build_backbone", lambda *a, **k: TinyBackbone())
    model = vb.VARSModel(TinyBackbone())
    cfg = {"model": {"pooling": "attention"}, "data": {"size": 32}}
    torch.save({"model": model.state_dict(), "config": cfg, "temperature": 2.0}, tmp_path / "b.pt")
    p = Predictor.from_checkpoint(tmp_path / "b.pt")
    assert p.temperature == 2.0 and p.size == 32
    off, act = p.predict_tensor(torch.randn(2, 3, 16, 32, 32))
    assert off.shape == (4,) and act.shape == (8,)
