"""VARS temel modeli (mvit_v2_s omurga + çok açılı birleştirme) — taslak.

Referans: Held ve ark., "VARS: Video Assistant Referee System" (SoccerNet-MVFoul).
torch yalnızca ``.[ml]`` ekstrasıyla kurulur; bu yüzden içe aktarma fonksiyon içindedir.
"""

from __future__ import annotations

from typing import Any


def build_model(config: dict[str, Any]) -> Any:
    """Yapılandırmaya göre VARS temel modelini oluşturur.

    TODO (İP-2): torchvision ``mvit_v2_s`` omurgası, görüş birleştirme
    (max / mean / attention) ve iki başlık (faul + sertlik, eylem türü).
    """
    try:
        import torch  # noqa: F401
    except ImportError as exc:  # pragma: no cover
        raise ImportError("PyTorch gerekli: pip install -e .[ml]") from exc
    raise NotImplementedError("İP-2 kapsamında uygulanacak.")
