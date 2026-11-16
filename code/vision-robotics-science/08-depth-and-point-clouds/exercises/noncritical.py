"""Exercise 7: keep the critical points and replace the others. Moved to random points of the
cloud's bounding box, then to copies of critical points: does the global feature change?"""
import _load  # noqa: F401
import numpy as np
import torch
from pointnets import trained
from shapes import clouds

model = trained(net="pointnet", pool="max")
x, y = clouds(200, seed=2)
rng = np.random.default_rng(0)
changed, same, right_box, right_copy = [], [], 0, 0
for cloud, label in zip(x, y, strict=True):
    with torch.no_grad():
        h = model.features(torch.tensor(cloud[None]))[0]
        g = h.max(0).values
    crit = np.unique(h.argmax(0).numpy())
    others = np.setdiff1d(np.arange(128), crit)
    box = cloud.copy()
    box[others] = rng.uniform(cloud.min(0), cloud.max(0), (len(others), 3))
    copy = cloud.copy()
    copy[others] = cloud[rng.choice(crit, len(others))]
    with torch.no_grad():
        gb = model.features(torch.tensor(box[None]))[0].max(0).values
        gc = model.features(torch.tensor(copy[None]))[0].max(0).values
        right_box += int(model(torch.tensor(box[None])).argmax() == label)
        right_copy += int(model(torch.tensor(copy[None])).argmax() == label)
    changed.append(float((gb - g).abs().max()))
    same.append(float((gc - g).abs().max()))
print(f"non-critical points moved into the box: feature changes by up to"
      f" {np.median(changed):.2f} (median), accuracy {right_box / len(x):.3f}")
print(f"non-critical points replaced by critical ones: feature changes by up to"
      f" {max(same):.1e}, accuracy {right_copy / len(x):.3f}")
