"""Boxes with corners in the wrong order, as a head that predicts corners gives."""
import numpy as np
from lab.detection import nms


def iou_by_hand(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])                # the overlap's width and height,
    h = min(a[3], b[3]) - max(a[1], b[1])                # negative when the boxes miss
    inter = max(w, 0) * max(h, 0)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union


rng = np.random.default_rng(0)
anchor, truth = np.array([24.0, 24.0, 40.0, 40.0]), np.array([26.0, 22.0, 42.0, 38.0])
boxes = anchor + rng.normal(0, 8, (10000, 4))        # an untrained head's corners
flipped = (boxes[:, 2] < boxes[:, 0]) | (boxes[:, 3] < boxes[:, 1])
print(f"{flipped.sum()} of 10000 boxes have x1 < x0 or y1 < y0")
v = np.array([iou_by_hand(b, truth) for b in boxes[flipped]])
print(f"their IoU with the truth: from {v.min():.2f} to {v.max():.2f}")
one = boxes[flipped][0]
print("one of them", one.round(1), "has IoU", iou_by_hand(one, one), "with itself")
copies = np.repeat(one[None], 10, 0)
scores, same = np.linspace(1, 0.5, 10), np.repeat(truth[None], 10, 0)
print("NMS at 0.5 keeps", len(nms(copies, scores)), "of 10 copies of it,",
      len(nms(same, scores)), "of 10 copies of the truth")
