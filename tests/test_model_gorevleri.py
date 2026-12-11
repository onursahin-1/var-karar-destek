"""Aşama 2-3 model işleri: alt küme eğitimi, hazır VARS ağırlıkları, değerlendirme,
kalibrasyon ve elle oynama çıktısı. torch yoksa (CI) atlanır."""

from __future__ import annotations

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from torch import nn  # noqa: E402

from faul_analizi.data import video_dataset as vd  # noqa: E402
from faul_analizi.models import vars_baseline as vb  # noqa: E402
from faul_analizi.models import vars_orijinal as vo  # noqa: E402


class Tiny(nn.Module):
    """(N, C, T, H, W) -> (N, dim); omurga yerine."""

    def __init__(self, dim=vb.FEATURE_DIM):
        super().__init__()
        self.proj = nn.Linear(3, dim)

    def forward(self, x):
        return self.proj(x.mean(dim=(2, 3, 4)))


def fake_reader(path):
    g = torch.Generator().manual_seed(abs(hash(str(path))) % 2**31)
    return torch.randint(0, 255, (100, 36, 64, 3), dtype=torch.uint8, generator=g)


def _event(i, n_views=2, offence="offence", severity="no_card", action="tackling", split="train"):
    return {
        "event_id": f"mvfoul_{split}_{i}",
        "group_id": f"g{i}",
        "source": "mvfoul",
        "split": split,
        "views": [{"view_id": v, "path": f"x/action_{i}/clip_{v}.mp4"} for v in range(n_views)],
        "label": {"offence": offence, "action": action, "severity": severity},
    }


def _write(path, events):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")


def _rows(split, n=6):
    return [
        _event(
            i,
            2 + i % 3,
            split=split,
            offence="no_offence" if i % 2 else "offence",
            severity="none" if i % 2 else "no_card",
            action="tackling" if i % 3 else "standing_tackling",
        )
        for i in range(n)
    ]


@pytest.fixture
def veri(tmp_path, monkeypatch):
    """Sahte olay dosyaları (tam + alt kümeler) ve sahte video okuyucu."""
    ev = tmp_path / "events"
    for split in ("train", "val", "test"):
        _write(ev / f"{split}.jsonl", _rows(split))
        _write(ev / "alt_kumeler" / f"mudahale_{split}.jsonl", _rows(split, 4))
        _write(ev / "alt_kumeler" / f"elle_oynama_{split}.jsonl", _rows(split, 2))
    orig_init = vd.MVFoulClips.__init__

    def init(self, *a, **k):
        k["reader"] = fake_reader
        orig_init(self, *a, **k)

    monkeypatch.setattr(vd.MVFoulClips, "__init__", init)
    monkeypatch.setattr(vb, "build_backbone", lambda *a, **k: Tiny())
    monkeypatch.setattr(vo, "build_backbone", lambda *a, **k: Tiny(vo.FEAT_DIM))
    return tmp_path, ev


# --- 1. Alt küme ile eğitim -------------------------------------------------------------


def test_events_path_alt_kume(tmp_path):
    from faul_analizi.training.train import events_path

    _write(tmp_path / "alt_kumeler" / "mudahale_val.jsonl", [_event(0)])
    _write(tmp_path / "val.jsonl", [_event(0)])
    assert events_path({"events": tmp_path}, "val") == tmp_path / "val.jsonl"
    p = events_path({"events": tmp_path, "subset": "mudahale"}, "val")
    assert p == tmp_path / "alt_kumeler" / "mudahale_val.jsonl"
    with pytest.raises(FileNotFoundError, match="dagilim"):
        events_path({"events": tmp_path, "subset": "mudahale"}, "test")


def test_train_alt_kume_cli(veri, monkeypatch):
    from faul_analizi.training import train as tr

    root, ev = veri
    cfg = {
        "experiment": "t",
        "data": {"root": str(root), "events": str(ev), "size": 32, "frames_per_clip": 4},
        "model": {"pooling": "attention", "pretrained": False},
        "train": {
            "epochs": 1,
            "batch_size": 2,
            "lr": 1e-3,
            "weight_decay": 0.0,
            "num_workers": 0,
            "device": "cpu",
        },
        "eval": {"output_dir": str(root / "out")},
    }
    monkeypatch.setattr(tr, "load_config", lambda p: json.loads(json.dumps(cfg)))
    assert tr.main(["--smoke", "--alt-kume", "mudahale"]) == 0
    out = root / "out" / "t_mudahale_smoke" / "seed0"
    assert (out / "best.pt").exists()
    state = torch.load(out / "best.pt", weights_only=False)
    assert state["config"]["data"]["subset"] == "mudahale"


# --- 2. Hazır VARS ağırlıkları ---------------------------------------------------------


def _ref_forward(net, x):
    """sn-mvfoul ``WeightedAggregate`` + ``MVAggregate`` ileri geçişi (squeeze'li hâli)."""
    agg = net.mvnetwork.aggregation_model
    b, v = x.shape[:2]
    aux = agg.model(x.transpose(0, 1).reshape(b * v, *x.shape[2:]))
    aux = torch.cat(torch.chunk(aux.unsqueeze(1), v, dim=0), dim=1)
    aux = torch.matmul(aux, agg.attention_weights)
    relu_res = torch.relu(torch.bmm(aux, aux.permute(0, 2, 1)))
    aux_sum = torch.sum(torch.reshape(relu_res, (b, v * v)).T, dim=0).unsqueeze(0)
    w = torch.div(torch.reshape(relu_res, (b, v * v)).T, aux_sum.squeeze(0)).T
    w = torch.sum(torch.reshape(w, (b, v, v)), 1)
    out = torch.sum(torch.mul(aux.squeeze(), w.unsqueeze(-1)), 1).squeeze()
    inter = net.mvnetwork.inter(out)
    return net.mvnetwork.fc_offence(inter), net.mvnetwork.fc_action(inter)


def test_vars_orijinal_matches_reference_and_mask():
    torch.manual_seed(0)
    net = vo.VARSOrijinal(Tiny(vo.FEAT_DIM)).eval()
    for b, v in [(1, 2), (1, 4), (3, 2)]:
        x = torch.randn(b, v, 3, 4, 8, 8)
        with torch.no_grad():
            po, pa = _ref_forward(net, x)
            r = net(x)
        assert torch.allclose(po.reshape(b, -1), r["offence_severity"], atol=1e-5)
        assert torch.allclose(pa.reshape(b, -1), r["action"], atol=1e-5)
    x = torch.randn(1, 3, 3, 4, 8, 8)
    xp = torch.cat([x, torch.zeros(1, 1, 3, 4, 8, 8)], 1)
    with torch.no_grad():
        a = net(x)["offence_severity"]
        c = net(xp, torch.tensor([[True, True, True, False]]))["offence_severity"]
    assert torch.allclose(a, c, atol=1e-6)


def test_vars_orijinal_key_names_match_sn_mvfoul():
    keys = set(vo.VARSOrijinal(Tiny(vo.FEAT_DIM)).state_dict())
    for k in (
        "mvnetwork.aggregation_model.attention_weights",
        "mvnetwork.aggregation_model.normReLu.0.weight",
        "mvnetwork.inter.2.weight",
        "mvnetwork.fc_offence.2.weight",
        "mvnetwork.fc_action.2.bias",
        "mvnetwork.aggregation_model.model.proj.weight",
    ):
        assert k in keys
    assert vo.VARSOrijinal(Tiny(vo.FEAT_DIM)).mvnetwork.fc_offence[2].out_features == 4


def test_vars_donusturme_ve_yukleme(veri, tmp_path):
    from faul_analizi.inference.predictor import Predictor

    src = vo.VARSOrijinal(Tiny(vo.FEAT_DIM))
    # sn-mvfoul kaydı: {"state_dict": ...}, DataParallel öneki ile
    wrapped = {"state_dict": {f"module.{k}": v for k, v in src.state_dict().items()}, "epoch": 14}
    torch.save(wrapped, tmp_path / "14_model.pth.tar")
    out = tmp_path / "vars_hazir" / "model.pt"
    assert vo.main(["--agirlik", str(tmp_path / "14_model.pth.tar"), "--cikti", str(out)]) == 0
    model, cfg, _ = vb.load_checkpoint(out)
    assert isinstance(model, vo.VARSOrijinal)
    assert cfg["data"]["resize"] == 256
    sd = model.state_dict()
    assert torch.equal(sd["mvnetwork.inter.1.weight"], src.state_dict()["mvnetwork.inter.1.weight"])
    p = Predictor.from_checkpoint(out)
    assert p.resize == 256 and p.size == 224

    bad = {"state_dict": {"baska.katman": torch.zeros(1)}}
    torch.save(bad, tmp_path / "bozuk.pth.tar")
    with pytest.raises(RuntimeError, match="uyuşmuyor"):
        vo.main(["--agirlik", str(tmp_path / "bozuk.pth.tar"), "--cikti", str(out)])


def test_preprocess_resize_matches_torchvision_transform():
    from torchvision.models.video import MViT_V2_S_Weights

    frames = torch.randint(0, 255, (16, 224, 398, 3), dtype=torch.uint8)
    ours = vd.preprocess_clip(frames, np.arange(16), 224, resize=256)
    tv = MViT_V2_S_Weights.KINETICS400_V1.transforms()(frames.permute(0, 3, 1, 2))
    assert ours.shape == tv.shape == (3, 16, 224, 224)
    # torchvision uint8 üzerinde ölçekler (yuvarlama), biz float üzerinde: küçük fark
    assert (ours - tv).abs().mean() < 0.02
    # resize verilmezse eski davranış (kısa kenar = size)
    assert vd.preprocess_clip(frames, np.arange(16), 224).shape == (3, 16, 224, 224)


# --- 3. Değerlendirme, açı karşılaştırması, kalibrasyon --------------------------------


def _ckpt(root, ev):
    model = vb.VARSModel(Tiny())
    cfg = {
        "experiment": "deneme",
        "model": {"pooling": "attention"},
        "data": {"size": 32, "frames_per_clip": 4},
    }
    path = root / "out" / "best.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "config": cfg}, path)
    return path


def test_degerlendir_aci_karsilastirma(veri):
    from faul_analizi.evaluation import degerlendir as de

    root, ev = veri
    ck = _ckpt(root, ev)
    rapor = root / "aci.md"
    args = ["--checkpoint", str(ck), "--veri", str(root), "--olaylar", str(ev), "--cihaz", "cpu"]
    args += ["--aci-sayilari", "1", "2", "0", "--num-workers", "0", "--rapor", str(rapor)]
    assert de.main(args) == 0
    out = json.loads((root / "out" / "degerlendirme_test.json").read_text(encoding="utf-8"))
    assert list(out["aci"]) == ["1", "2", "tümü"]
    assert out["en_az_aci"] == 2
    # aynı olaylar, farklı açı sayısı
    assert len({m["n"] for m in out["aci"].values()}) == 1
    assert [t["n_views"] for t in out["tahminler"]["1"]] == [1] * out["aci"]["1"]["n"]
    assert max(t["n_views"] for t in out["tahminler"]["tümü"]) == 4
    assert "| tümü |" in rapor.read_text(encoding="utf-8")

    # yalnızca tüm açılar (0): --en-az-aci verilmeden çalışmalı
    args = ["--checkpoint", str(ck), "--veri", str(root), "--olaylar", str(ev), "--cihaz", "cpu"]
    assert de.main(args + ["--aci-sayilari", "0", "--num-workers", "0"]) == 0
    out = json.loads((root / "out" / "degerlendirme_test.json").read_text(encoding="utf-8"))
    assert out["en_az_aci"] == 1 and out["aci"]["tümü"]["n"] == 6


def test_kalibre_fonksiyonu_asiri_guveni_duzeltir():
    from faul_analizi.uncertainty import kalibre as ka
    from faul_analizi.uncertainty.calibration import selective_prediction, softmax

    rng = np.random.default_rng(0)
    y = rng.integers(0, 4, 400)
    logits = rng.normal(size=(400, 4))
    logits[np.arange(400), y] += 1.0
    logits *= 4  # aşırı güvenli model
    k = ka.kalibre(logits, y, rng.normal(size=(400, 8)), kapsama=0.7)
    assert k["temperature"] > 1.5
    assert selective_prediction(softmax(logits, k["temperature"]), k["threshold"])[1] >= 0.7
    assert 0 < k["action_threshold"] < 1
    rows = ka.secici_tablo(softmax(logits, k["temperature"]), y)
    assert rows[0]["kapsama"] >= rows[-1]["kapsama"]


def test_kalibre_cli_kontrol_noktasina_yazar(veri):
    from faul_analizi.inference.predictor import Predictor
    from faul_analizi.uncertainty import kalibre as ka

    root, ev = veri
    ck = _ckpt(root, ev)
    args = ["--checkpoint", str(ck), "--veri", str(root), "--olaylar", str(ev), "--cihaz", "cpu"]
    assert ka.main(args + ["--num-workers", "0", "--rapor", str(root / "k.md")]) == 0
    state = torch.load(ck, weights_only=False)
    assert {"temperature", "threshold", "action_threshold", "kalibrasyon"} <= set(state)
    assert "elle_oynama" in json.loads((root / "out" / "kalibrasyon.json").read_text("utf-8"))
    p = Predictor.from_checkpoint(ck)
    assert p.temperature == state["temperature"]
    assert p.threshold == state["threshold"]
    assert p.action_threshold == state["action_threshold"]
    assert "Sıcaklık T" in (root / "k.md").read_text(encoding="utf-8")


# --- 4. Elle oynama: "inceleme gerekli + Kural 12" ------------------------------------


def _tahmin(**kw):
    from faul_analizi.data.dagilim import VARS_ACTIONS, VARS_CLASSES
    from faul_analizi.inference.predictor import Tahmin

    off = dict(zip(VARS_CLASSES, [0.05, 0.85, 0.05, 0.05], strict=True))
    act = {a: 0.3 if a == "challenge" else 0.1 for a in VARS_ACTIONS}
    return Tahmin(offence_probs=off, action_probs=act, esik=0.6, **kw)


def test_elle_oynama_isaretli():
    t = _tahmin(elle_oynama=True)
    assert t.inceleme_gerekli and t.kapsam_disi
    assert t.kural_tur == "handball" and t.kural_refs == ["IFAB_Law12_1"]
    text = t.ozet()
    assert "Kural 12.1" in text and "İnceleme gerekli" in text and "Öneri:" not in text
    assert t.to_dict()["kural_refs"] == ["IFAB_Law12_1"]


def test_dusuk_tur_guveni_kapsam_disi():
    assert not _tahmin().inceleme_gerekli  # karar güveni 0,85, tür eşiği yok
    t = _tahmin(tur_esik=0.4)  # tür güveni 0,3 < 0,4
    assert t.kapsam_disi and t.inceleme_gerekli
    assert "kapsamı dışında" in t.ozet() and "Öneri:" in t.ozet()
    assert not _tahmin(tur_esik=0.2).kapsam_disi


def test_predict_elle_oynama_parametresi():
    from faul_analizi.inference.predictor import Predictor

    pred = Predictor(vb.VARSModel(Tiny()), size=32, reader=lambda p, s, e: fake_reader(p)[s:e])
    r = pred.predict(["a.mp4", "b.mp4"], contact_frames=50, elle_oynama=True)
    assert r.elle_oynama and r.inceleme_gerekli
    assert not pred.predict(["a.mp4"], contact_frames=50).elle_oynama
