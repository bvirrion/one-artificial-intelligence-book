"""Boxes and their evaluation: IoU, non-maximum suppression, matching, average precision and the Hungarian
assignment. Book 14, chapter 2; used in chapters 3, 4, 6 and 17.

A box is (x0, y0, x1, y1) in pixels with x0 <= x1 and y0 <= y1; arrays of boxes are (n, 4).
"""
import numpy as np
from scipy.optimize import linear_sum_assignment


def area(b):
    b = np.asarray(b, float).reshape(-1, 4)
    return np.clip(b[:, 2] - b[:, 0], 0, None) * np.clip(b[:, 3] - b[:, 1], 0, None)


def iou(a, b):
    """IoU of every box of a (n, 4) with every box of b (m, 4): (n, m). Empty or inverted boxes give 0."""
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    w = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    h = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    inter = w * h
    union = area(a)[:, None] + area(b)[None, :] - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)


def nms(boxes, scores, threshold=0.5):
    """Greedy non-maximum suppression: indices of the boxes kept, by decreasing score. A box is dropped when its
    IoU with a kept box of higher score exceeds threshold."""
    order = np.argsort(-np.asarray(scores), kind="stable")
    boxes = np.asarray(boxes, float).reshape(-1, 4)
    keep = []
    while len(order):
        i, order = order[0], order[1:]
        keep.append(int(i))
        if len(order):
            order = order[iou(boxes[i], boxes[order])[0] <= threshold]
    return np.array(keep, np.int64)


def match(boxes, scores, gt, threshold=0.5):
    """Match predictions to ground truth, highest score first: each prediction takes the unmatched true box it
    overlaps most, if their IoU is at least threshold. Returns, in decreasing score order, whether each prediction
    is a true positive and the order itself."""
    order = np.argsort(-np.asarray(scores), kind="stable")
    ious = iou(np.asarray(boxes).reshape(-1, 4)[order], gt)
    taken = np.zeros(len(np.asarray(gt).reshape(-1, 4)), bool)
    tp = np.zeros(len(order), bool)
    for k in range(len(order)):
        if ious.shape[1] == 0:
            break
        cand = np.where(taken, -1.0, ious[k])
        j = int(cand.argmax())
        if cand[j] >= threshold:
            taken[j], tp[k] = True, True
    return tp, order


def average_precision(preds, gts, threshold=0.5):
    """AP of one class over a set of images, by the all-points rule: the area under the precision-recall curve
    after replacing each precision by the highest precision at any equal or larger recall.

    preds: per image, (boxes (k, 4), scores (k,)); gts: per image, boxes (m, 4).
    Returns (ap, recall, precision), the last two along the ranked list of all predictions."""
    scores, flags = [], []
    total = sum(len(np.asarray(g).reshape(-1, 4)) for g in gts)
    for (boxes, sc), gt in zip(preds, gts, strict=True):
        tp, order = match(boxes, sc, gt, threshold)
        scores.append(np.asarray(sc, float)[order])
        flags.append(tp)
    if total == 0:
        return float("nan"), np.zeros(0), np.zeros(0)
    scores, flags = np.concatenate(scores) if scores else np.zeros(0), np.concatenate(flags) if flags else np.zeros(0)
    ranked = flags[np.argsort(-scores, kind="stable")]
    tp = np.cumsum(ranked)
    recall = tp / total
    precision = tp / np.arange(1, len(ranked) + 1)
    envelope = np.maximum.accumulate(precision[::-1])[::-1] if len(precision) else precision
    steps = np.diff(np.concatenate([[0.0], recall]))
    return float((steps * envelope).sum()), recall, precision


def mean_ap(preds, gts, num_classes, threshold=0.5):
    """Mean of the per-class APs over the classes present in the ground truth.

    preds: per image, (boxes, scores, labels); gts: per image, (boxes, labels). Returns (map, per-class APs)."""
    aps = []
    for c in range(num_classes):
        p = [(np.asarray(b).reshape(-1, 4)[np.asarray(lab) == c], np.asarray(s)[np.asarray(lab) == c])
             for b, s, lab in preds]
        g = [np.asarray(b).reshape(-1, 4)[np.asarray(lab) == c] for b, lab in gts]
        aps.append(average_precision(p, g, threshold)[0])
    present = [a for a in aps if not np.isnan(a)]
    return float(np.mean(present)) if present else float("nan"), aps


def hungarian(cost):
    """The assignment of rows to columns with the least total cost, for a rectangular cost matrix: (rows, cols),
    min(n, m) pairs. Scipy's linear_sum_assignment does the work."""
    rows, cols = linear_sum_assignment(np.asarray(cost, float))
    return rows, cols
