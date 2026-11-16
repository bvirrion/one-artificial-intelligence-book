"""Exercise 6: RoIAlign against RoI pooling's rounding. The mask head reads each true box exactly,
then with the box snapped outward to a grid of q pixels, as RoI pooling snaps boxes to the cells
of a feature map of stride q; the pasted masks are scored against the truth."""
import _load  # noqa: F401
import numpy as np
import torch
from instances import crop, paste, trained
from segnets import data

head, val = trained(), data()[1]
for q in (1, 2, 4, 8):
    ious = []
    for s in val:
        boxes = s.boxes if q == 1 else np.c_[np.floor(s.boxes[:, :2] / q) * q,
                                              np.ceil(s.boxes[:, 2:] / q) * q]
        with torch.no_grad():
            logits = head(crop(np.repeat(s.image[None], len(boxes), 0), boxes))
        for m, b, t in zip(logits, boxes, s.masks, strict=True):
            p = paste(m, b[None]).numpy() > 0
            ious.append((p & t).sum() / max((p | t).sum(), 1))
    name = "exact boxes" if q == 1 else f"boxes snapped to {q} pixels"
    print(f"{name:>25}: mean mask IoU {np.mean(ious):.3f}, below 0.5: {np.mean(np.array(ious) < 0.5):.1%}")
