"""Masaüstü uygulama giriş noktası (PySide6). Kurulum: ``pip install -e .[app]``.

Kullanım::

    faul-analizi                     # boş pencere, Ctrl+O ile video aç
    faul-analizi aci1.mp4 aci2.mp4   # açıları doğrudan aç (en fazla 4)

Kısayollar için ``faul_analizi.app.oynatici`` modülüne bakın.
"""

from __future__ import annotations

import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv if argv is None else argv
    try:
        from PySide6.QtWidgets import QApplication

        from faul_analizi.app.oynatici import Inceleme
    except ImportError as exc:
        print(f"PySide6 bulunamadı ({exc}). Kurmak için: pip install -e .[app]", file=sys.stderr)
        return 1

    from dotenv import load_dotenv

    load_dotenv()
    app = QApplication(argv)
    app.setApplicationName("Faul Analizi")
    window = Inceleme()
    videos = [Path(a) for a in argv[1:] if Path(a).is_file()]
    if videos:
        window.load_videos(videos)
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
