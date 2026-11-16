"""Average precision: match ranked predictions to the truth, then the area under the
precision-recall curve; on a ranking small enough to check by hand, then on a simulated
detector."""
import numpy as np
from lab.detection import iou, mean_ap
from lab.detscenes import make_scenes


def match(boxes, scores, gt, threshold=0.5):
    order = np.argsort(-scores, kind="stable")           # highest score first
    ious = iou(boxes[order], gt)
    taken, tp = np.zeros(len(gt), bool), np.zeros(len(order), bool)
    for k in range(len(order)):
        cand = np.where(taken, -1.0, ious[k])            # a matched truth is out of reach
        if len(gt) and cand.max() >= threshold:
            taken[cand.argmax()] = tp[k] = True
    return tp, order


def average_precision(preds, gts, threshold=0.5):
    scores, flags = [], []
    for (boxes, sc), gt in zip(preds, gts, strict=True):
        tp, order = match(boxes, sc, gt, threshold)
        scores, flags = scores + list(sc[order]), flags + list(tp)
    tp = np.cumsum(np.array(flags)[np.argsort(-np.array(scores), kind="stable")])
    recall, precision = tp / sum(len(g) for g in gts), tp / np.arange(1, len(tp) + 1)
    envelope = np.maximum.accumulate(precision[::-1])[::-1]  # best at this recall or more
    return np.sum(np.diff(recall, prepend=0) * envelope), recall, precision


gts = [np.array([[0, 0, 10, 10], [20, 0, 30, 10]]), np.array([[0, 0, 12, 12]])]
preds = [(np.array([[1, 0, 11, 10], [0, 1, 10, 11], [40, 40, 50, 50], [21, 1, 31, 11]]),
          np.array([0.9, 0.8, 0.7, 0.4])),
         (np.array([[0, 0, 12, 11], [5, 5, 9, 9]]), np.array([0.6, 0.5]))]
ap, recall, precision = average_precision(preds, gts)
for k, (r, p) in enumerate(zip(recall, precision, strict=True)):
    print(f"rank {k + 1}: recall {r:.3f}  precision {p:.3f}")
print(f"AP {ap:.4f}")


def simulated(scene, rng):
    """A fair detector: finds 85 % of the objects, jitters their boxes, sometimes repeats
    a box, and adds about one false box an image; its scores favour the true boxes."""
    boxes, scores, labels = [], [], []
    for box, label in zip(scene.boxes, scene.labels, strict=True):
        for _ in range((rng.random() < 0.85) + (rng.random() < 0.3)):
            boxes.append(box + rng.normal(0, 1.5, 4))
            scores.append(rng.uniform(0.3, 1.0))
            labels.append(label)
    for _ in range(rng.poisson(1.0)):
        c, s = rng.uniform(8, 56, 2), rng.uniform(6, 20)
        boxes.append(np.r_[c - s / 2, c + s / 2])
        scores.append(rng.uniform(0.0, 0.7))
        labels.append(rng.integers(4))
    return np.array(boxes).reshape(-1, 4), np.array(scores), np.array(labels, int)


rng = np.random.default_rng(0)
val = make_scenes(300, seed=2)
found = [simulated(s, rng) for s in val]
truth = [(s.boxes, s.labels) for s in val]
per_class = [average_precision([(b[lab == c], sc[lab == c]) for b, sc, lab in found],
                               [g[gl == c] for g, gl in truth])[0] for c in range(4)]
print("AP per class", np.round(per_class, 4), f"mAP {np.mean(per_class):.4f},"
      f" lab.detection.mean_ap {mean_ap(found, truth, 4)[0]:.4f}")
for t in (0.5, 0.75, 0.9):
    print(f"mAP at IoU {t}: {mean_ap(found, truth, 4, threshold=t)[0]:.4f}")
coco = np.mean([mean_ap(found, truth, 4, threshold=t)[0] for t in np.arange(0.5, 0.96, 0.05)])
print(f"mean over IoU 0.50, 0.55, ..., 0.95: {coco:.4f}")
