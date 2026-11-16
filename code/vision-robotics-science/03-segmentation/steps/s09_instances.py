"""Instances: ch. 2's detector finds each circle's box, the mask head draws the circle inside
it, and the count is the number of boxes kept (the head trained once, then read from the
cache)."""
import numpy as np
import torch
from instances import crop, detector, paste, trained
from lab.detscenes import images, make_scenes
from scipy import ndimage

two = make_scenes(2000, seed=7, n_objects=(2, 2), shapes=("circle",), colours=("red",),
                  max_overlap=0.4)
pairs = [s for s in two if len(s.boxes) == 2]
touching = [s for s in pairs if ndimage.label(s.masks.any(0))[1] == 1]
apart = [s for s in pairs if ndimage.label(s.masks.any(0))[1] == 2][:len(touching)]
model, anchors, detect = detector()
head = trained()


def instances(scenes, keep=0.5):
    """Per scene, the kept boxes' scores and their masks pasted back, (k, 64, 64)."""
    out = []
    for s, (boxes, scores, _) in zip(scenes, detect(model, images(scenes), anchors),
                                     strict=True):
        boxes, scores = boxes[scores > keep], scores[scores > keep]
        with torch.no_grad():
            logits = head(crop(np.repeat(s.image[None], len(boxes), 0), boxes))
        masks = [paste(m, b[None]).numpy() > 0 for m, b in zip(logits, boxes, strict=True)]
        out.append((scores, np.array(masks, bool).reshape(-1, 64, 64)))
    return out


def best_iou(pred, truth):
    inter = (pred[:, None] & truth[None]).sum((2, 3))
    union = (pred[:, None] | truth[None]).sum((2, 3))
    return (inter / np.maximum(union, 1)).max(0)          # for each true mask, its best


for name, scenes in [("apart", apart), ("touching", touching)]:
    found = instances(scenes)
    counts = np.array([len(m) for _, m in found])
    ious = np.concatenate([best_iou(m, s.masks) if len(m) else np.zeros(2)
                           for (_, m), s in zip(found, scenes, strict=True)])
    hist = np.bincount(counts, minlength=4)[:4].tolist()
    print(f"{name:>8}: {len(scenes)} scenes; median IoU per circle {np.median(ious):.3f};"
          f" scenes with 0, 1, 2, 3 instances: {hist}")
