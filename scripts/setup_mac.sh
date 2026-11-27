#!/usr/bin/env bash
# macOS (ve Linux) geliştirme ortamı kurulumu
set -euo pipefail
cd "$(dirname "$0")/.."

PY="${PYTHON:-python3.11}"
"$PY" -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[dev]"
# Apple Silicon'da PyTorch MPS desteğiyle standart wheel'den gelir:
pip install -e ".[ml,app]"
pre-commit install
[ -f .env ] || cp .env.example .env
python scripts/benchmark_hardware.py
echo "Kurulum tamam. Etkinleştirmek için: source .venv/bin/activate"
