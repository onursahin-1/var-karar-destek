"""Masaüstü uygulama giriş noktası (PySide6). Kurulum: ``pip install -e .[app]``.

Planlanan kısayollar: B = başlangıç, T = temas, S = bitiş işaretleme.
"""

from __future__ import annotations

import sys


def main() -> int:
    try:
        from PySide6.QtWidgets import QApplication, QLabel, QMainWindow
    except ImportError:
        print("PySide6 bulunamadı. Kurmak için: pip install -e .[app]", file=sys.stderr)
        return 1

    app = QApplication(sys.argv)
    window = QMainWindow()
    window.setWindowTitle("Faul Analizi - Hakem Karar Destek")
    window.setCentralWidget(QLabel("Henüz video yüklenmedi."))
    window.resize(1280, 720)
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
