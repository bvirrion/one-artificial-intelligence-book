"""Precision-recall curves on the 300 held-out scenes, all classes pooled (a box must match a true box
of its own class), for the one-stage detector with cross-entropy and with focal loss, and the
set-prediction detector; and mAP against training step for the three (all cached runs)."""
import sys
from pathlib import Path

import numpy as np
from lab.detection import match

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata/vision-robotics-science" / HERE.name
sys.path.insert(0, str(HERE / "steps"))


def pooled_curve(found, scenes, classes=4):
    scores, flags = [], []
    for (b, sc, lab), s in zip(found, scenes, strict=True):
        for c in range(classes):
            tp, order = match(b[lab == c], sc[lab == c], s.boxes[s.labels == c])
            scores += list(sc[lab == c][order])
            flags += list(tp)
    rank = np.argsort(-np.array(scores), kind="stable")
    tp = np.cumsum(np.array(flags)[rank])
    total = sum(len(s.boxes) for s in scenes)
    return tp / total, tp / np.arange(1, len(tp) + 1)


def thin(recall, precision, n=120):
    """At most n points, always keeping the last, so the plotted curve has its true end."""
    keep = np.unique(np.r_[np.linspace(0, len(recall) - 1, n).round().astype(int), len(recall) - 1])
    return recall[keep], precision[keep]


if __name__ == "__main__":
    import detector
    import detr
    from lab.detscenes import images
    OUT.mkdir(parents=True, exist_ok=True)
    _, val = detector.data()
    a = detector.anchors()
    runs = {"ce": detector.detect(detector.trained(), images(val), a),
            "focal": detector.detect(detector.trained(focal=True), images(val), a),
            "set": detr.detect(detr.trained(), images(val))}
    for name, found in runs.items():
        r, p = thin(*pooled_curve(found, val))
        np.savetxt(OUT / f"pr_{name}.csv", np.c_[r, p], fmt="%.4f", delimiter=",",
                   header="recall,precision", comments="")
        print(f"{name}: final recall {r[-1]:.3f}, precision there {p[-1]:.3f}")
    curves = {"ce": detector.trained(steps=10000, every=500).history,
              "focal": detector.trained(steps=10000, every=500, focal=True).history,
              "set": detr.trained().history}
    for name, h in curves.items():
        np.savetxt(OUT / f"map_{name}.csv", np.array([[row[0], row[-1]] for row in h]),
                   fmt="%.4f", delimiter=",", header="step,map", comments="")
        print(f"{name}: mAP {h[-1][-1]:.3f} at step {h[-1][0]}")
