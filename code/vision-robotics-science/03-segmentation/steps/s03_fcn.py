"""A fully convolutional network: class scores at 1/8 of the side, upsampled bilinearly to
every pixel; trained for 2,000 steps (once, then read from the cache)."""
import numpy as np
from lab.detscenes import images, make_scene
from segnets import class_map, data, mean_iou, predict, trained

model, (_, val) = trained("fcn"), data()
truth = np.stack([class_map(s) for s in val])
print("step   loss  mean IoU")
for step, loss, miou in model.history:
    print(f"{step:4d}  {loss:.3f}  {miou:.3f}")
pred = predict(model, images(val))
miou, per_class = mean_iou(pred, truth)
print(f"pixel accuracy {(pred == truth).mean():.3f}, mean IoU {miou:.3f},"
      f" per class {np.round(per_class, 3).tolist()}")
for row in predict(model, make_scene(6).image[None])[0, 36:52, 22:38]:   # the crop of s01
    print("".join(".cstx"[v] for v in row))
