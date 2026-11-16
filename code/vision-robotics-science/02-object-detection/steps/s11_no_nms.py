"""Decoding the trained detector's 192 anchors per image, without suppressing anything."""
import numpy as np
from detector import anchors, data, detect, trained
from lab.detection import iou, match, mean_ap
from lab.detscenes import images

model, (_, val), a = trained(), data(), anchors()
found = detect(model, images(val), a, threshold=0.05, nms_at=None)
truth = [(s.boxes, s.labels) for s in val]
print(f"boxes per image above score 0.05: {np.mean([len(f[1]) for f in found]):.1f};"
      f" above 0.5: {np.mean([(f[1] > 0.5).sum() for f in found]):.1f};"
      f" true objects per image {np.mean([len(s.boxes) for s in val]):.2f}")
hits = [(iou(s.boxes, b[sc > 0.5]) >= 0.5).sum(1)
        for s, (b, sc, _) in zip(val, found, strict=True)]
print("boxes above 0.5 on each true object (IoU >= 0.5): mean"
      f" {np.mean(np.concatenate(hits)):.2f}, most {np.concatenate(hits).max()}")
tp = np.concatenate([match(b[sc > 0.5], sc[sc > 0.5], s.boxes)[0]
                     for s, (b, sc, _) in zip(val, found, strict=True)])
print(f"precision of the boxes above 0.5: {tp.mean():.3f}")
print(f"mAP without NMS {mean_ap(found, truth, 4)[0]:.3f};"
      f" with NMS at 0.5 {mean_ap(detect(model, images(val), a), truth, 4)[0]:.3f}")
