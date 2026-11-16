"""A convention bug: rays built as much graphics code builds them, with the camera
looking down its -z axis and y up, fed to a scene whose cameras look down +z with
y down."""
import torch
from nerf import all_rays, cameras, composite, samples, two_spheres

cam = cameras()[0]
o, d = all_rays([cam])
w, h = cam.size
u, v = torch.meshgrid(torch.arange(w) + 0.5, torch.arange(h) + 0.5, indexing="xy")
x = (u.flatten() - cam.K[0, 2]) / cam.K[0, 0]
y = (v.flatten() - cam.K[1, 2]) / cam.K[1, 1]
R = torch.tensor(cam.R, dtype=torch.float32)
graphics = torch.stack([x, -y, -torch.ones_like(x)], 1) @ R          # -z forward, y up
graphics = graphics / graphics.norm(dim=1, keepdim=True)
for name, dirs in (("lab convention (+z forward)", d),
                   ("graphics convention (-z forward)", graphics)):
    t = samples(len(o), 64)
    _, wts = composite(*two_spheres(o[:, None] + t[..., None] * dirs[:, None]), t)
    angle = torch.rad2deg(torch.acos((dirs * d).sum(1).clamp(-1, 1))).mean()
    print(f"{name}: {(wts.sum(1) > 0.5).sum()} of {len(o)} pixels see a sphere,"
          f"\n  rays {angle:.0f} degrees from the true ones on average")
