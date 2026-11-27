# Windows (PowerShell) geliştirme ortamı kurulumu
# Çalıştırma: powershell -ExecutionPolicy Bypass -File scripts\setup_windows.ps1
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")

py -3.11 -m venv .venv
& .\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev]"

# NVIDIA GPU varsa CUDA'lı PyTorch (sürümü https://pytorch.org adresinden kontrol edin):
# pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -e ".[ml,app]"

pre-commit install
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
python scripts\benchmark_hardware.py
Write-Host "Kurulum tamam. Etkinlestirmek icin: .\.venv\Scripts\Activate.ps1"
