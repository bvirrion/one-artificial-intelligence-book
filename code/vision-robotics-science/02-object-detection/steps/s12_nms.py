"""Greedy NMS at three thresholds, on the held-out scenes and on crowded ones."""
import numpy as np
from detector import anchors, data, detect, trained
from lab.detection import iou, mean_ap
from lab.detscenes import images, make_scenes

model, (_, val), a = trained(), data(), anchors()
crowded = make_scenes(300, seed=5, max_overlap=0.7)      # objects may overlap up to IoU 0.7
for name, scenes in [("held-out", val), ("crowded", crowded)]:
    truth = [(s.boxes, s.labels) for s in scenes]
    close = [(iou(s.boxes, s.boxes) - np.eye(len(s.boxes))).max(1) > 0.3 for s in scenes]
    print(f"{name}: {sum(c.sum() for c in close)} objects overlap another at IoU above 0.3")
    for t in (0.3, 0.5, 0.7):
        found = detect(model, images(scenes), a, nms_at=t)
        hit = [(iou(s.boxes, f[0]) >= 0.5).any(1) for s, f in zip(scenes, found, strict=True)]
        near = np.concatenate([h[c] for h, c in zip(hit, close, strict=True)])
        per_image = np.mean([len(f[1]) for f in found])
        print(f"  NMS at {t}: {per_image:.2f} boxes per image, recall"
              f" {np.mean(np.concatenate(hit)):.3f}, on those objects {near.mean():.3f},"
              f" mAP {mean_ap(found, truth, 4)[0]:.3f}")
