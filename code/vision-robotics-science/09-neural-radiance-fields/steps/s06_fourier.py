"""The same network on Fourier features of the position: x and sin, cos of 2^k pi x
for k = 0..5 (L = 6), so 39 inputs instead of 3. Same views, same steps."""
import numpy as np
from nerf import cameras, psnr, render, trained, views

model = trained(L=6)
print(f"trained in {model.seconds / 60:.1f} min")
for name, cams in (("training", cameras()), ("held-out", cameras(held_out=True))):
    scores = [psnr(render(model, c), v)
              for c, v in zip(cams, views(cams), strict=True)]
    print(f"{name} views: PSNR {np.mean(scores):.1f} dB")
for step, batch, held in model.history[::2]:
    print(f"step {step:4d}: PSNR on the batch {batch:.1f} dB, held-out {held:.1f} dB")
