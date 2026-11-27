"""Kural 12 / TFF metinleri üzerinde madde önerisi (retrieval) — taslak.

Hedef: 50 olay-madde çiftinde top-3 isabet >= %80.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class RuleChunk:
    """Kural metninden bir parça."""

    chunk_id: str
    source: str  # "IFAB_Law12" veya "TFF"
    article: str
    text: str


def top_k(query: str, chunks: list[RuleChunk], k: int = 3) -> list[RuleChunk]:
    """Sorguya en ilgili ``k`` kural parçasını döndürür.

    TODO (İP-5): TF-IDF / BM25 veya gömme tabanlı benzerlik.
    """
    raise NotImplementedError("İP-5 kapsamında uygulanacak.")
