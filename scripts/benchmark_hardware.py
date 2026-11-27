"""Donanım bilgisini yazdırır: PyTorch sürümü ve kullanılabilir cihaz (CUDA / MPS / CPU)."""

from __future__ import annotations

import platform


def main() -> None:
    print(f"İşletim sistemi : {platform.system()} {platform.release()} ({platform.machine()})")
    print(f"Python          : {platform.python_version()}")
    try:
        import torch
    except ImportError:
        print("PyTorch kurulu değil (pip install -e .[ml]).")
        return
    print(f"PyTorch         : {torch.__version__}")
    if torch.cuda.is_available():
        print(f"Cihaz           : cuda ({torch.cuda.get_device_name(0)})")
    elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        print("Cihaz           : mps (Apple Silicon)")
    else:
        print("Cihaz           : cpu")
    # TODO (İP-4): 3 açılı analizin CPU'da <= 5 sn hedefi için süre ölçümü.


if __name__ == "__main__":
    main()
