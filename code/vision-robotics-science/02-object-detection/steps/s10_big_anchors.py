"""The same detector with the anchor sizes of a detector made for 600-pixel images."""
import numpy as np
from detector import anchors, assign, trained
from lab.detection import iou
from lab.detscenes import make_scenes

model = trained(sizes=(128.0, 256.0, 512.0))
print(f"{model.settings['positives']:.2f} positive anchors per image")
print("step  objectness  class    box   mAP")
for step, l_obj, l_cls, l_box, m in model.history:
    print(f"{step:4d}  {l_obj:10.3f} {l_cls:6.3f} {l_box:6.3f} {m:5.3f}")

a = anchors((128.0, 256.0, 512.0))
for s in make_scenes(3, seed=1):
    t = assign(a, s.boxes)
    print(f"objects {len(s.boxes)}; best IoUs {np.round(iou(a, s.boxes).max(0), 4)};"
          f" positive anchors {np.nonzero(t > 0)[0].tolist()}")
