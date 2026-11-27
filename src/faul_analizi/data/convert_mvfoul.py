"""SoccerNet-MVFoul ek açıklamalarını ortak JSON olay şemasına dönüştürür (taslak).

Hedef: train 2916 / val 411 / test 301 olay, doğrulayıcıdan %100 geçiş.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any


def convert_annotations(mvfoul_root: Path, split: str) -> list[dict[str, Any]]:
    """Bir bölümün ``annotations.json`` dosyasını ortak şemaya çevirir.

    TODO (İP-1): MVFoul alanlarını (Offence, Action class, Severity, Clips)
    ``faul_analizi.data.schema.EVENT_SCHEMA`` alanlarına eşle.
    """
    raise NotImplementedError("İP-1 kapsamında uygulanacak.")


def main() -> None:
    parser = argparse.ArgumentParser(description="MVFoul -> ortak olay şeması")
    parser.add_argument("--mvfoul-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--split", choices=["train", "valid", "test"], required=True)
    args = parser.parse_args()
    convert_annotations(args.mvfoul_root, args.split)


if __name__ == "__main__":
    main()
