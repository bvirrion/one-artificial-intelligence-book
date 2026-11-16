"""Weekend problem: a product turntable viewer. An ellipse from a 3D covariance by hand,
four splats over one pixel, memory per splat, when densification should stop, and the
named result: bytes and milliseconds per view for the splats and the NeRF at about equal
PSNR on this scene, measured, with the multiply-adds per pixel that explain them."""
import time

import _load  # noqa: F401
import numpy as np
import splats
import torch
from lab.camera import Camera, intrinsics, look_at
from splats import fitted, nerf

torch.set_num_threads(1)
# Part I: scales 0.2, 0.01, 0.1 m, turned 60 degrees about the vertical, 2 m away, f = 36
f, z, a = 36.0, 2.0, np.radians(60)
var_u = (0.2 * np.cos(a)) ** 2 + (0.01 * np.sin(a)) ** 2
print(f"Part I by hand: variances {var_u * (f / z) ** 2:.4f} and {0.1 ** 2 * (f / z) ** 2:.4f} px^2")
cam = Camera(intrinsics(f, (32, 32)), *look_at((0, -z, 0), (0, 0, 0)), (32, 32))
q = torch.tensor([[np.cos(a / 2), 0, 0, np.sin(a / 2)]], dtype=torch.float32)
_, cov2d, _ = splats.project(torch.zeros(1, 3), splats.covariance(torch.tensor([[0.2, 0.01, 0.1]]), q), cam)
print("Part I code:", (cov2d[0] - 0.3 * torch.eye(2)).double().numpy().round(4).tolist())
# Part II: four splats of alpha 0.6 over one pixel
T = np.cumprod([1.0] + [0.4] * 4)
print(f"Part II: weights {(T[:-1] * 0.6).round(4).tolist()}, background {T[-1]:.4f};"
      f" transmittance below 1e-4 after {int(np.ceil(np.log(1e-4) / np.log(0.4)))} splats")
# Part III: memory
for name, n in (("ours", 14), ("degree-3 harmonics", 59)):
    print(f"Part III: {name} {4 * n} bytes per splat; a million splats {4 * n:.0f} MB")
# Part IV: growth per event and held-out PSNR of the grown fit
grown = fitted(init="surface", densify=True)
print("Part IV: added per event", [c + s for _, c, s, _, _ in grown.events])
print("Part IV: held-out every 250 steps", [round(h[2], 1) for h in grown.history])
# Part V: the named result
field, splat = nerf.trained(L=6), fitted(init="surface")
held = nerf.cameras(held_out=True)
truth = nerf.views(held)


def timed(draw):
    times = []
    for _ in range(10):
        begin = time.perf_counter()
        with torch.no_grad():
            draw()
        times.append(time.perf_counter() - begin)
    return 1000 * float(np.median(times))


macs = sum(m.in_features * m.out_features for m in field.modules() if isinstance(m, torch.nn.Linear))
for name, model, draw, per_pixel in (
        ("NeRF, L = 6", field, lambda: nerf.render(field, held[0]), 48 * macs),
        ("500 splats", splat, lambda: splat.render(held[0]), 500 * 6)):
    score = np.mean([nerf.psnr(nerf.render(model, c) if model is field else splat.render(c).detach().numpy(), v)
                     for c, v in zip(held, truth, strict=True)])
    numbers = sum(p.numel() for p in model.parameters())
    print(f"Part V: {name}: held-out {score:.1f} dB, {numbers} numbers = {4 * numbers / 1000:.0f} kB,"
          f" {per_pixel} multiply-adds per pixel, {timed(draw):.1f} ms per view")
