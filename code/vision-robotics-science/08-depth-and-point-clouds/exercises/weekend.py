"""Weekend problem: a robot vacuum with one camera 1.2 m above the floor. Depth from a
disparity by hand, the scale a single image cannot give, a Chamfer distance by hand, a
check of PointNet's invariance, and the camera-height trick: the scale-invariant model's
depths rescaled so that the floor at the bottom of the image is where a camera at a known
height must see it."""
import _load  # noqa: F401
import numpy as np
import torch
from depthnet import abs_rel, data, predict, trained
from pointnets import PointNet
from rooms import camera

print("Part I: f = 140 pixels, b = 0.06 m, d = 4.2 pixels:"
      f" Z = {140 * 0.06 / 4.2:.2f} m; with d = 4.0: {140 * 0.06 / 4.0:.2f} m")

model = trained(loss="si")
ims, truth = data(300, seed=2)
big_ims, big_truth = data(300, seed=2, scale=2.0)
pred, big_pred = predict(model, ims), predict(model, big_ims)
print(f"Part II: median predicted depth, rooms as built {np.median(pred):.2f} m,"
      f" twice as large {np.median(big_pred):.2f} m; true {np.median(truth):.2f}"
      f" and {np.median(big_truth):.2f} m")

a = np.array([[0.0, 0.0], [2.0, 0.0]])
b = np.array([[0.0, 1.0], [2.0, 0.0], [3.0, 0.0]])
d = ((a[:, None] - b[None]) ** 2).sum(-1)
print(f"Part III: a to b {d.min(1).tolist()}, b to a {d.min(0).tolist()},"
      f" Chamfer {d.min(1).mean() + d.min(0).mean():.4f}")

torch.manual_seed(0)
net, cloud = PointNet("max").eval(), torch.randn(1, 128, 3)
with torch.no_grad():
    gap = (net(cloud) - net(cloud[:, torch.randperm(128)])).abs().max()
print(f"Part IV: untrained PointNet, a cloud against its shuffle:"
      f" largest difference {gap:.1e}")


def floor_depth(cam, height):
    """Depth along the optical axis at which each pixel's ray meets the floor, for a camera
    `height` metres above it; inf where the ray does not go down."""
    o, d = cam.rays(1)
    with np.errstate(divide="ignore"):
        t = np.where(d[:, 2] < 0, -height / d[:, 2], np.inf)
    return (t * (d @ cam.R[2])).reshape(cam.size[1], cam.size[0])


print("Part V: the camera-height trick, bottom three rows taken as floor")
for name, p, z, scale in (("as built", pred, truth, 1.0),
                          ("twice as large", big_pred, big_truth, 2.0)):
    cam = camera(scale=scale)
    expected = floor_depth(cam, 1.2 * scale)[-3:]          # the known height of this camera
    k = np.median(expected[None] / p[:, -3:], axis=(1, 2))
    fixed = p * k[:, None, None]
    print(f"  {name}: camera at {1.2 * scale:.1f} m; relative error {abs_rel(p, z):.3f}"
          f" as predicted, {abs_rel(fixed, z):.3f} rescaled by the floor")
