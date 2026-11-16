"""Exercise 7: a slice nobody defined: recall at IoU 0.5 of the objects by how much of each is
hidden behind others, for the first and the 16 x 16 detector (detections above 0.3)."""
import _load  # noqa: F401
import numpy as np
from lab.detection import iou
from smalldet import detect, test_set, trained

test = test_set()
bands = ((0.0, 0.0), (0.0, 0.25), (0.25, 0.5), (0.5, 1.0))
for name, model in (("first", trained()), ("16 x 16", trained(grid=16))):
    found = detect(model, test, threshold=0.3)
    hidden, hit = [], []
    for s, (boxes, _, labels) in zip(test, found, strict=True):
        m = iou(s.boxes, boxes) if len(boxes) else np.zeros((len(s.boxes), 0))
        same = s.labels[:, None] == labels[None, :]
        hit += list(((m >= 0.5) & same).any(1))
        hidden += [o["occluded"] for o in s.meta]
    hidden, hit = np.array(hidden), np.array(hit)
    parts = []
    for lo, hi in bands:
        sel = hidden == 0 if hi == 0 else (hidden > lo) & (hidden <= hi)
        parts.append(f"{lo:.2f}-{hi:.2f}: {hit[sel].mean():.2f} ({sel.sum()})")
    print(f"{name}: recall by hidden share " + "; ".join(parts))
