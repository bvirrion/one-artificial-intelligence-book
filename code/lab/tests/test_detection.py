"""IoU, NMS, matching, average precision and the Hungarian assignment against hand cases and brute force."""
import itertools

import numpy as np
import pytest
from lab.detection import area, average_precision, hungarian, iou, match, mean_ap, nms


def test_iou_hand_cases():
    a = np.array([0, 0, 10, 10])
    assert iou(a, [10, 0, 20, 10])[0, 0] == 0.0          # touching along an edge
    assert iou(a, [2, 2, 7, 7])[0, 0] == pytest.approx(25 / 100)   # nested
    assert iou(a, [20, 20, 30, 30])[0, 0] == 0.0         # disjoint
    assert iou(a, [5, 0, 15, 10])[0, 0] == pytest.approx(50 / 150)
    assert iou(a, a)[0, 0] == 1.0


def test_iou_is_symmetric_bounded_and_safe_on_bad_boxes():
    rng = np.random.default_rng(0)
    lo = rng.uniform(0, 50, (40, 2))
    boxes = np.concatenate([lo, lo + rng.uniform(1, 20, (40, 2))], 1)
    m = iou(boxes, boxes)
    assert np.allclose(m, m.T) and m.min() >= 0 and m.max() <= 1 and np.allclose(np.diag(m), 1)
    inverted = np.array([[10, 10, 0, 0], [5, 5, 5, 9]])
    assert np.all(iou(inverted, boxes) == 0) and np.all(area(inverted) == 0)


def test_nms_keeps_the_best_of_each_cluster():
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [30, 30, 40, 40], [31, 30, 41, 40], [0, 0, 10, 10.5]])
    scores = np.array([0.9, 0.8, 0.7, 0.95, 0.1])
    assert nms(boxes, scores, 0.5).tolist() == [3, 0]
    assert nms(boxes, scores, 0.99).tolist() == [3, 0, 1, 2, 4]
    assert nms(np.zeros((0, 4)), np.zeros(0)).tolist() == []


def test_match_takes_each_truth_once():
    gt = np.array([[0, 0, 10, 10]])
    tp, order = match(np.array([[0, 0, 10, 10], [0, 0, 10, 10]]), np.array([0.5, 0.9]), gt)
    assert order.tolist() == [1, 0] and tp.tolist() == [True, False]
    tp, _ = match(np.zeros((2, 4)), np.array([0.5, 0.4]), np.zeros((0, 4)))
    assert tp.tolist() == [False, False]


def brute_ap(flags, total):
    """All-points AP straight from the definition: at each recall level reached, the best precision at or past it."""
    flags = np.asarray(flags, bool)
    rec = np.cumsum(flags) / total
    prec = np.cumsum(flags) / np.arange(1, len(flags) + 1)
    ap, last = 0.0, 0.0
    for k in range(len(flags)):
        if flags[k]:
            ap += (rec[k] - last) * prec[k:].max()
            last = rec[k]
    return ap


def test_average_precision_against_brute_force():
    rng = np.random.default_rng(1)
    for _ in range(20):
        n = rng.integers(1, 6)
        gt = [np.array([[20 * i, 0, 20 * i + 10, 10] for i in range(n)], float)]
        k = rng.integers(1, 9)
        which = rng.integers(0, n + 1, k)   # n means a box on nothing
        boxes = np.array([[20 * w, 0, 20 * w + 10, 10] if w < n else [500, 500, 510, 510] for w in which], float)
        scores = rng.permutation(k) / k + 0.01
        ap, rec, prec = average_precision([(boxes, scores)], gt)
        tp, _ = match(boxes, scores, gt[0])
        assert ap == pytest.approx(brute_ap(tp, n))
        assert rec[-1] <= 1 and np.all(np.diff(rec) >= 0)


def test_perfect_and_empty_cases():
    gt = [np.array([[0, 0, 5, 5]]), np.array([[1, 1, 9, 9], [20, 20, 30, 30]])]
    preds = [(g, np.linspace(1, 0.5, len(g))) for g in gt]
    assert average_precision(preds, gt)[0] == pytest.approx(1.0)
    assert average_precision([(np.zeros((0, 4)), np.zeros(0))] * 2, gt)[0] == 0.0
    assert np.isnan(average_precision([(np.zeros((0, 4)), np.zeros(0))], [np.zeros((0, 4))])[0])
    m, aps = mean_ap([(g, np.ones(len(g)), np.zeros(len(g), int)) for g in gt],
                     [(g, np.zeros(len(g), int)) for g in gt], num_classes=2)
    assert m == pytest.approx(1.0) and np.isnan(aps[1])


def test_hungarian_against_brute_force():
    rng = np.random.default_rng(2)
    for _ in range(10):
        cost = rng.uniform(0, 1, (5, 5))
        rows, cols = hungarian(cost)
        best = min(sum(cost[i, p[i]] for i in range(5)) for p in itertools.permutations(range(5)))
        assert cost[rows, cols].sum() == pytest.approx(best)
    rows, cols = hungarian(rng.uniform(0, 1, (8, 3)))
    assert len(rows) == 3 and len(set(rows.tolist())) == 3
