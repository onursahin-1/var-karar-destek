"""Bölümler arası veri sızıntısı denetimi.

Aynı ``group_id`` (ör. aynı maç/pozisyon) birden fazla bölümde yer almamalıdır.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping
from typing import Any


def find_group_leakage(events: Iterable[Mapping[str, Any]]) -> dict[str, set[str]]:
    """Birden fazla bölümde görülen ``group_id`` değerlerini ve bölümlerini döndürür."""
    splits_by_group: dict[str, set[str]] = defaultdict(set)
    for ev in events:
        splits_by_group[ev["group_id"]].add(ev["split"])
    return {g: s for g, s in splits_by_group.items() if len(s) > 1}


def assert_no_leakage(events: Iterable[Mapping[str, Any]]) -> None:
    """Sızıntı varsa ``ValueError`` fırlatır."""
    leaks = find_group_leakage(events)
    if leaks:
        sample = ", ".join(f"{g}->{sorted(s)}" for g, s in list(leaks.items())[:5])
        raise ValueError(f"{len(leaks)} group_id birden fazla bölümde: {sample}")
