"""A point in, a mask out: the image is encoded once, the point becomes a token that attends
to the image, and the token read against every pixel's features is the mask (trained once,
then read from the cache)."""
import numpy as np
import torch
from lab.detscenes import make_scene
from prompted import data, mask_iou, trained

model, (_, val) = trained(outputs=1), data()
print("step   loss  mask IoU")
for step, loss, iou in model.history:
    print(f"{step:4d}  {loss:.3f}  {iou:.3f}")
scene = make_scene(6)
for k, m in enumerate(scene.masks):
    ys, xs = np.nonzero(m)
    point = torch.tensor([[xs.mean() + 0.5, ys.mean() + 0.5]], dtype=torch.float32)
    with torch.no_grad():
        masks, score = model(torch.tensor(scene.image[None]), point)
    iou = mask_iou(masks[:, 0], torch.tensor(m[None], dtype=torch.float32)).item()
    print(f"object {k} ({scene.meta[k]['shape']}), point {point[0].round().int().tolist()}:"
          f" {int((masks > 0).sum())} pixels painted for {m.sum()}, IoU {iou:.3f}")
