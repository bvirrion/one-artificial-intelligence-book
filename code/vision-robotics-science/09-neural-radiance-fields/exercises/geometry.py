"""Exercise 7: what the fields learnt about shape. Density on a 48 x 48 x 23 grid over the
scene from 10 cm above the floor, thresholded at 5 per metre, against the true solids (two
spheres and a box); and the share of the density there that lies outside every solid
("floaters")."""
import _load  # noqa: F401
import torch
from nerf import SCENE, trained

g = torch.linspace(-1.6, 1.6, 48)
z = torch.linspace(0.1, 1.6, 23)
pts = torch.stack(torch.meshgrid(g, g, z, indexing="ij"), -1).reshape(-1, 3)
solid = torch.zeros(len(pts), dtype=torch.bool)
for c, r, _, _ in SCENE.spheres:
    solid |= (pts - torch.tensor(c)).norm(dim=1) < r
for low, high, _ in SCENE.boxes:
    solid |= ((pts >= torch.tensor(low)) & (pts <= torch.tensor(high))).all(1)
for L in (0, 2, 6, 10):
    with torch.no_grad():
        sigma, _ = trained(L=L)(pts, torch.zeros_like(pts))
    occ = sigma > 5
    iou = (occ & solid).sum() / (occ | solid).sum()
    print(f"L = {L:2d}: occupancy IoU {iou:.3f}; density outside the solids"
          f" {sigma[~solid].sum() / sigma.sum():.0%}")
