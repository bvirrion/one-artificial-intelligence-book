"""Fixed samples: the same 48 bin midpoints on every ray at every step, against a
fresh draw in each bin (stratified). Both fields rendered on the held-out views
with the 48 midpoints and with 192."""
import numpy as np
from nerf import cameras, psnr, render, trained, views

held = cameras(held_out=True)
truth = views(held)
fields = (("stratified", trained(L=6)), ("fixed", trained(L=6, rule="midpoint")))
for name, model in fields:
    scores = [psnr(np.stack([render(model, c, n=n) for c in held]), truth)
              for n in (48, 192)]
    print(f"trained with {name:>10} samples: last batch {model.history[-1][1]:.1f} dB;"
          f"\n  held-out PSNR {scores[0]:.1f} dB at 48 samples,"
          f" {scores[1]:.1f} dB at 192")
