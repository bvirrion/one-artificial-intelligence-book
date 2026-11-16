"""Average precision on masks: the matching rule of ch. 2 with mask IoU in place of box IoU,
on the held-out scenes of ch. 2, whose box mAP at 0.5 was 0.813 for this detector."""
import numpy as np
from instances import found
from lab.detscenes import SHAPES
from segnets import data


def mask_iou(a, b):
    inter = (a[:, None] & b[None]).sum((2, 3))
    union = (a[:, None] | b[None]).sum((2, 3))
    return inter / np.maximum(union, 1)


def ap(ranked, total):
    """All-points AP from the true-positive flags of a ranked list (ch. 2's rule)."""
    tp = np.cumsum(ranked)
    recall, precision = tp / total, tp / np.arange(1, len(ranked) + 1)
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    return float((np.diff(np.r_[0.0, recall]) * envelope).sum())


def mask_ap(results, scenes, c, threshold=0.5):
    scores, flags, total = [], [], 0
    for (sc, lab, masks), s in zip(results, scenes, strict=True):
        p, t = masks[lab == c], s.masks[s.labels == c]
        total += len(t)
        order = np.argsort(-sc[lab == c], kind="stable")
        m, taken = mask_iou(p[order], t), np.zeros(len(t), bool)
        for k in range(len(order)):                         # highest score first
            free = np.where(taken, -1.0, m[k]) if len(t) else np.array([-1.0])
            j = int(free.argmax())
            flags.append(bool(free[j] >= threshold))
            if flags[-1]:
                taken[j] = True
        scores += sc[lab == c][order].tolist()
    return ap(np.array(flags)[np.argsort(-np.array(scores), kind="stable")], total)


val = data()[1]
results = found(val)
for threshold in (0.5, 0.75):
    aps = [mask_ap(results, val, c, threshold) for c in range(len(SHAPES))]
    print(f"mask AP at IoU {threshold}: {np.mean(aps):.3f};"
          f" per class {dict(zip(SHAPES, np.round(aps, 3).tolist(), strict=True))}")
