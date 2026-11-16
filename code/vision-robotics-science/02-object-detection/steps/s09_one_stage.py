"""The one-stage detector of detector.py, trained for 2,000 steps on 2,000 scenes (once; later
calls read it from the cache): its three losses and its mAP on 300 held-out scenes."""
from detector import trained

model = trained()
print(f"{model.settings['positives']:.2f} positive anchors per image")
print("step  objectness  class    box   mAP")
for step, l_obj, l_cls, l_box, m in model.history:
    print(f"{step:4d}  {l_obj:10.3f} {l_cls:6.3f} {l_box:6.3f} {m:5.3f}")
