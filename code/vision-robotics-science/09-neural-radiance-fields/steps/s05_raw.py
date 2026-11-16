"""The field as an MLP on raw coordinates (L = 0), fitted to the 20 training views,
once and then cached: PSNR on the training views and on 5 held-out views, and the
curve on the way."""
import numpy as np
from nerf import cameras, psnr, render, trained, views

model = trained(L=0)
print(f"trained in {model.seconds / 60:.1f} min")
for name, cams in (("training", cameras()), ("held-out", cameras(held_out=True))):
    scores = [psnr(render(model, c), v)
              for c, v in zip(cams, views(cams), strict=True)]
    print(f"{name} views: PSNR {np.mean(scores):.1f} dB")
for step, batch, held in model.history[::2]:
    print(f"step {step:4d}: PSNR on the batch {batch:.1f} dB, held-out {held:.1f} dB")
