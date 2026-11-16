"""500 splats at random places, fitted to chapter 9's 20 views with Adam on all 14 numbers
of each: 3,000 steps, one whole view per step. Cached."""
import numpy as np
from splats import fitted, nerf

model = fitted(init="random", n=500)
print(f"fitted in {model.seconds / 60:.1f} min; {len(model.means)} splats")
for name, cams in (("training", nerf.cameras()), ("held-out", nerf.cameras(held_out=True))):
    scores = [nerf.psnr(model.render(c).detach().numpy(), v)
              for c, v in zip(cams, nerf.views(cams), strict=True)]
    print(f"{name} views: PSNR {np.mean(scores):.1f} dB")
for step, batch, held, _ in model.history[1::2]:
    print(f"step {step:4d}: PSNR on the view {batch:.1f} dB, held-out {held:.1f} dB")
field = nerf.trained(L=6)
print(f"chapter 9's NeRF (L = 6): held-out {field.history[-1][2]:.1f} dB, "
      f"trained in {field.seconds / 60:.1f} min")
