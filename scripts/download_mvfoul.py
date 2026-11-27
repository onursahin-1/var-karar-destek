"""SoccerNet-MVFoul indirme betiği.

Parola ``.env`` dosyasındaki ``SOCCERNET_PASSWORD`` değişkeninden okunur; ekrana
yazılmaz. Veri ``data/SoccerNet/mvfouls`` altına iner (``data/`` git dışıdır).

Kullanım::

    pip install SoccerNet
    python scripts/download_mvfoul.py --dry-run     # ayarları kontrol et
    python scripts/download_mvfoul.py               # 224p (varsayılan)
    python scripts/download_mvfoul.py --version 720p
"""

from __future__ import annotations

import argparse
import os
import sys
import zipfile
from pathlib import Path

SPLITS = ["train", "valid", "test", "challenge"]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data-dir", type=Path, default=Path(os.environ.get("DATA_DIR", "data")))
    p.add_argument("--splits", nargs="+", default=SPLITS, choices=SPLITS)
    p.add_argument("--version", choices=["224p", "720p"], default="224p")
    p.add_argument("--no-extract", action="store_true", help="zip dosyalarını açma")
    p.add_argument("--dry-run", action="store_true", help="indirmeden ayarları göster")
    args = p.parse_args(argv)

    from dotenv import load_dotenv

    load_dotenv()
    password = (os.environ.get("SOCCERNET_PASSWORD") or "").strip()
    target = args.data_dir / "SoccerNet"
    print(f"Hedef: {target / 'mvfouls'} | bölümler: {args.splits} | sürüm: {args.version}")
    print(f"Parola .env'de: {'var' if password else 'YOK'}")
    if not password:
        print(".env dosyasına SOCCERNET_PASSWORD=... satırını ekleyin.", file=sys.stderr)
        return 1
    if args.dry_run:
        return 0

    try:
        from SoccerNet.Downloader import SoccerNetDownloader
    except ImportError:
        print("SoccerNet paketi yok. Kurmak için: pip install SoccerNet", file=sys.stderr)
        return 1

    dl = SoccerNetDownloader(LocalDirectory=str(target))
    kwargs = {"task": "mvfouls", "split": args.splits, "password": password}
    if args.version == "720p":
        kwargs["version"] = "720p"
    dl.downloadDataTask(**kwargs)

    if not args.no_extract:
        for z in sorted((target / "mvfouls").glob("*.zip")):
            out = z.with_suffix("")
            if out.exists():
                print(f"Atlandı (zaten açık): {out.name}")
                continue
            print(f"Açılıyor: {z.name}")
            with zipfile.ZipFile(z) as f:
                f.extractall(out, pwd=password.encode())
    print("Bitti.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
