"""The set-prediction detector of detr.py, trained for 20,000 steps (once; then read from the
cache): mAP against training step beside the one-stage detector, NMS added after the fact, and
the eight queries on one held-out scene."""
import detector
import numpy as np
import torch
from detr import CLASSES, detect, trained
from lab.detection import mean_ap, nms
from lab.detscenes import SHAPES, images

model, (_, val) = trained(), detector.data()
ce, focal = ({s: m for s, *_, m in detector.trained(steps=10000, every=500, focal=f).history}
             for f in (False, True))
print(" step   set loss   mAP: set  one stage  focal")
for step, loss, m in model.history[1::2]:
    print(f"{step:5d}   {loss:8.3f}   {m:8.3f}  {ce.get(step, np.nan):9.3f}"
          f"  {focal.get(step, np.nan):5.3f}")

found = detect(model, images(val))
truth = [(s.boxes, s.labels) for s in val]
with_nms = [(b[k], sc[k], lab[k]) for b, sc, lab in found for k in [nms(b, sc, 0.5)]]
print(f"mAP without NMS {mean_ap(found, truth, CLASSES)[0]:.3f};"
      f" with NMS at 0.5 {mean_ap(with_nms, truth, CLASSES)[0]:.3f}")

scene = val[2]
with torch.no_grad():
    logits, boxes = model(torch.tensor(scene.image[None]))
p = logits[0].softmax(-1).numpy()
for k, b in zip(scene.labels, scene.boxes, strict=True):
    cx, cy = (b[:2] + b[2:]) / 2
    print(f"truth:   {SHAPES[k]:>9}          box centre ({cx:4.1f}, {cy:4.1f})"
          f" size {b[2] - b[0]:4.1f} x {b[3] - b[1]:4.1f}")
for q in range(8):
    label = "no object" if p[q].argmax() == CLASSES else SHAPES[p[q].argmax()]
    cx, cy, w, h = boxes[0, q].numpy() * 64
    print(f"query {q}: {label:>9} p = {p[q].max():.2f}  box centre ({cx:4.1f}, {cy:4.1f})"
          f" size {w:4.1f} x {h:4.1f}")
