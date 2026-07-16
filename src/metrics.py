"""Small ranking metrics used by both recommendation models."""

from __future__ import annotations

import math
from collections.abc import Sequence


def precision_at_k(ranked_ids: Sequence[int], relevant_ids: set[int], k: int) -> float:
    if k <= 0:
        raise ValueError("k must be positive.")
    if not ranked_ids:
        return 0.0
    hits = sum(1 for item in ranked_ids[:k] if item in relevant_ids)
    return hits / k


def recall_at_k(ranked_ids: Sequence[int], relevant_ids: set[int], k: int) -> float:
    if k <= 0:
        raise ValueError("k must be positive.")
    if not relevant_ids:
        return 0.0
    hits = sum(1 for item in ranked_ids[:k] if item in relevant_ids)
    return hits / len(relevant_ids)


def reciprocal_rank_at_k(ranked_ids: Sequence[int], relevant_ids: set[int], k: int) -> float:
    if k <= 0:
        raise ValueError("k must be positive.")
    for rank, item in enumerate(ranked_ids[:k], start=1):
        if item in relevant_ids:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(ranked_ids: Sequence[int], relevant_ids: set[int], k: int) -> float:
    if k <= 0:
        raise ValueError("k must be positive.")
    if not relevant_ids:
        return 0.0

    dcg = 0.0
    for rank, item in enumerate(ranked_ids[:k], start=1):
        if item in relevant_ids:
            dcg += 1.0 / math.log2(rank + 1)

    ideal_hits = min(len(relevant_ids), k)
    ideal_dcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / ideal_dcg if ideal_dcg else 0.0


def jaccard_similarity(left: set[str], right: set[str]) -> float:
    if not left and not right:
        return 0.0
    union = left | right
    if not union:
        return 0.0
    return len(left & right) / len(union)
