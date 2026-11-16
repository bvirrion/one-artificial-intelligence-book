"""Needles: the fitted splats seen from above, where no training camera went."""
import numpy as np
import torch
from lab.camera import ring
from splats import fitted, nerf

model = fitted(init="surface", n=500, densify=True, prune=True)
field = nerf.trained(L=6)                                   # chapter 9's NeRF
above = ring(5, 1.5, 4.0, (0, 0, 0.4), nerf.F, nerf.SIZE)   # 4 m up, 1.5 m out
for name, cams in (("held-out, on the ring", nerf.cameras(held_out=True)),
                   ("above", above)):
    pairs = list(zip(cams, nerf.views(cams), strict=True))
    with torch.no_grad():
        ours = np.mean([nerf.psnr(model.render(c).numpy(), v) for c, v in pairs])
    theirs = np.mean([nerf.psnr(nerf.render(field, c), v) for c, v in pairs])
    print(f"{name}: PSNR {ours:.1f} dB; chapter 9's NeRF {theirs:.1f} dB")
s = np.sort(model.scales().detach().numpy(), 1)
ratio = s[:, 2] / s[:, 0]                              # longest axis over shortest
print(f"axis ratios: median {np.median(ratio):.1f},"
      f" above 10: {(ratio > 10).mean():.0%}, above 30: {(ratio > 30).mean():.0%},"
      f"\n  largest {ratio.max():.0f}")
