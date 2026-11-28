"""3 açılı pozisyon analizinin CPU süresini ölçer (#15 hedefi: ≤ 5 sn).

Eğitilmiş model gerekmez: ağırlıklar hızı etkilemediği için ``--checkpoint``
verilmezse rastgele ağırlıklı aynı model kullanılır. Video verilmezse geçici sentetik
videolar üretilir (varsayılan 720p, 25 fps, 6 sn; yayın kliplerine yakın).

Örnekler::

    python scripts/benchmark_cpu.py
    python scripts/benchmark_cpu.py --views 3 --height 1080 --quantize
    python scripts/benchmark_cpu.py --videos a.mp4 b.mp4 c.mp4 --contact 75
    python scripts/benchmark_cpu.py --checkpoint outputs/.../best.pt --json sonuc.json
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import tempfile
from pathlib import Path

HEDEF_SN = 5.0


def make_video(path: Path, height: int, seconds: float, fps: int = 25) -> None:
    """Hareketli desenli sentetik H.264 video (tamamen düz renk çözmeyi ucuzlatır)."""
    import av
    import numpy as np

    width = (height * 16 // 9) // 2 * 2
    rng = np.random.default_rng(0)
    base = rng.integers(0, 255, (height, width, 3), dtype=np.uint8)
    with av.open(str(path), "w") as c:
        s = c.add_stream("libx264", rate=fps)
        s.width, s.height, s.pix_fmt = width, height, "yuv420p"
        for i in range(int(seconds * fps)):
            img = np.roll(base, 4 * i, axis=1)
            for pkt in s.encode(av.VideoFrame.from_ndarray(img, "rgb24")):
                c.mux(pkt)
        for pkt in s.encode():
            c.mux(pkt)


def build_predictor(args):
    import torch

    from faul_analizi.inference.predictor import Predictor, quantize_linear
    from faul_analizi.models.vars_baseline import build_model

    if args.threads:
        torch.set_num_threads(args.threads)
    if args.checkpoint:
        return Predictor.from_checkpoint(args.checkpoint, quantize=args.quantize)
    model = build_model({"model": {"pretrained": False}})
    if args.quantize:
        model = quantize_linear(model.eval())
    return Predictor(model)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="CPU'da pozisyon analizi süre ölçümü")
    p.add_argument("--views", type=int, default=3)
    p.add_argument("--videos", type=Path, nargs="+", default=None)
    p.add_argument("--contact", type=int, default=75, help="temas karesi")
    p.add_argument("--height", type=int, default=720, help="sentetik video yüksekliği")
    p.add_argument("--seconds", type=float, default=6.0, help="sentetik video süresi")
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--threads", type=int, default=None)
    p.add_argument("--quantize", action="store_true", help="int8 dinamik nicemleme")
    p.add_argument("--checkpoint", type=Path, default=None)
    p.add_argument("--json", type=Path, default=None, help="sonucu dosyaya yaz")
    args = p.parse_args(argv)

    import torch

    tmp = tempfile.TemporaryDirectory()
    if args.videos:
        videos = list(args.videos)
    else:
        print(f"Sentetik video üretiliyor: {args.views} × {args.height}p, {args.seconds} sn")
        videos = []
        for i in range(args.views):
            path = Path(tmp.name) / f"aci{i}.mp4"
            make_video(path, args.height, args.seconds)
            videos.append(path)

    predictor = build_predictor(args)
    nicem = "açık" if args.quantize else "kapalı"
    print(
        f"CPU: {platform.processor() or platform.machine()} | torch {torch.__version__} | "
        f"iş parçacığı {torch.get_num_threads()} | nicemleme {nicem}"
    )
    predictor.predict(videos, args.contact)  # ısınma
    runs = []
    for i in range(args.repeats):
        r = predictor.predict(videos, args.contact)
        runs.append(r.sureler)
        print(f"  {i + 1}. ölçüm: " + ", ".join(f"{k} {v:.2f} sn" for k, v in r.sureler.items()))
    tmp.cleanup()

    med = {k: round(statistics.median(r[k] for r in runs), 3) for k in runs[0]}
    gecti = med["toplam"] <= HEDEF_SN
    print(
        f"\nOrtanca: toplam {med['toplam']:.2f} sn (okuma {med['okuma']:.2f}, ön işleme "
        f"{med['onisleme']:.2f}, model {med['model']:.2f}) → hedef ≤ {HEDEF_SN:.0f} sn: "
        f"{'GEÇTİ' if gecti else 'GEÇMEDİ'}"
    )
    if args.json:
        result = {
            "views": len(videos),
            "height": None if args.videos else args.height,
            "threads": torch.get_num_threads(),
            "quantize": args.quantize,
            "torch": torch.__version__,
            "cpu": platform.processor() or platform.machine(),
            "ortanca_sn": med,
            "olcumler": runs,
            "hedef_sn": HEDEF_SN,
            "gecti": gecti,
        }
        args.json.write_text(json.dumps(result, ensure_ascii=False, indent=2), "utf-8")
    return 0 if gecti else 1


if __name__ == "__main__":
    sys.exit(main())
