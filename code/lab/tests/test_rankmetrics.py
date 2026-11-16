"""lab.rankmetrics: hand-computed values for recall, precision, reciprocal rank, DCG and nDCG; one item or a set
per row; coverage; the bootstrap holds its mean."""
import numpy as np
import pytest
from lab.rankmetrics import bootstrap, coverage, dcg_at_k, hits, ndcg_at_k, precision_at_k, recall_at_k, reciprocal_rank


def test_single_item_rows():
    ranked = np.array([[3, 1, 2], [5, 6, 7], [9, 8, 4]])
    truth = np.array([1, 0, 4])
    assert hits(ranked, truth).tolist() == [[False, True, False], [False] * 3, [False, False, True]]
    assert recall_at_k(ranked, truth, 2).tolist() == [1, 0, 0]
    assert recall_at_k(ranked, truth, 3).tolist() == [1, 0, 1]
    assert reciprocal_rank(ranked, truth).tolist() == pytest.approx([0.5, 0, 1 / 3])


def test_sets():
    ranked = np.array([[1, 2, 3, 4], [4, 3, 2, 1]])
    truth = [{1, 4}, {9}]
    assert recall_at_k(ranked, truth, 2).tolist() == [0.5, 0]
    assert precision_at_k(ranked, truth, 4).tolist() == [0.5, 0]
    assert coverage(ranked, 10, 2) == 0.4


def test_dcg():
    g = np.array([[3.0, 2.0, 0.0, 1.0]])
    assert dcg_at_k(g, 4)[0] == pytest.approx(3 + 2 / np.log2(3) + 1 / np.log2(5))
    assert ndcg_at_k(np.array([[3.0, 2.0, 1.0]]), 3)[0] == pytest.approx(1.0)
    assert ndcg_at_k(np.array([[0.0, 0.0]]), 2)[0] == 0.0
    ideal = np.array([[3.0, 3.0, 3.0, 3.0]])
    assert ndcg_at_k(g, 4, ideal=ideal)[0] < 1


def test_bootstrap():
    v = np.r_[np.ones(300), np.zeros(700)]
    mean, low, high = bootstrap(v, n=500)
    assert mean == pytest.approx(0.3) and low < 0.3 < high and high - low < 0.07
