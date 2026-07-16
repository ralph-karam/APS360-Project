from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

from metrics import ndcg_at_k, precision_at_k, recall_at_k, reciprocal_rank_at_k


def test_precision_and_recall_at_k():
    ranked = [10, 20, 30, 40]
    relevant = {20, 40}

    assert precision_at_k(ranked, relevant, 2) == 0.5
    assert recall_at_k(ranked, relevant, 2) == 0.5


def test_reciprocal_rank_at_k():
    ranked = [10, 20, 30]
    relevant = {30}

    assert reciprocal_rank_at_k(ranked, relevant, 3) == 1 / 3
    assert reciprocal_rank_at_k(ranked, relevant, 2) == 0.0


def test_ndcg_at_k_is_one_for_ideal_ranking():
    ranked = [20, 40, 10]
    relevant = {20, 40}

    assert ndcg_at_k(ranked, relevant, 3) == 1.0
