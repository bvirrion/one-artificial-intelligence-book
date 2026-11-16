"""Pruning: every 100 steps, remove the splats whose opacity fell below 0.005."""
import time

import torch
from splats import fitted, nerf

cam = nerf.cameras(held_out=True)[0]
print("growth   pruning   splats  held-out PSNR  ms per image  minutes")
for grow, cut in ((False, False), (True, False), (True, True)):
    model = fitted(init="surface", n=500, densify=grow, prune=cut)
    begin = time.perf_counter()
    with torch.no_grad():
        for _ in range(20):
            model.render(cam)
    ms = (time.perf_counter() - begin) / 20 * 1000
    print(f"{grow!s:6s}   {cut!s:7s}   {len(model.means):6d}  {model.history[-1][2]:13.1f}"
          f"  {ms:12.1f}  {model.seconds / 60:7.1f}")
