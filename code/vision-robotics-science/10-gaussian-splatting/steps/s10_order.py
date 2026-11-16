"""The sorting bug: the front-to-back formula fed splats sorted back to front."""
import numpy as np
import torch
from splats import fitted, nerf

model = fitted(init="surface", n=500, densify=True, prune=True)
cams = nerf.cameras(held_out=True)
truth = nerf.views(cams)
print(f"truth: mean colour {truth.mean((0, 2, 3)).round(2)}")
for order in ("front", "back"):
    with torch.no_grad():
        images = np.stack([model.render(c, order=order).numpy() for c in cams])
    score = np.mean([nerf.psnr(a, b) for a, b in zip(images, truth, strict=True)])
    off = (np.abs(images - truth).max(1) > 0.1).mean()     # worst channel, per pixel
    print(f"sorted {order:5s} first: mean colour {images.mean((0, 2, 3)).round(2)},"
          f"\n  PSNR {score:.1f} dB, pixels off by more than 0.1: {off:.0%}")
