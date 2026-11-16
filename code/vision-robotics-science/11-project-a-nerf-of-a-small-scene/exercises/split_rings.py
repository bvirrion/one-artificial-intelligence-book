"""Exercise 4: the same 40 pictures, all on the low ring or split 20 low and 20 high; both
with the grid and 6,000 steps."""
import _load  # noqa: F401
import numpy as np
from roomnerf import held_out, psnr, render, trained, views

held = held_out()
truth = {k: views(v) for k, v in held.items()}
for name, change in (("40 low", {}), ("20 low + 20 high", {"low": 20, "high": 20})):
    model = trained(grid=True, steps=6000, **change)
    s = {k: np.mean([psnr(render(model, c, model.grid), v) for c, v in zip(cams, truth[k], strict=True)])
         for k, cams in held.items()}
    print(f"{name}: ring {s['ring']:.1f} dB, above {s['above']:.1f} dB, {model.seconds / 60:.1f} min")
