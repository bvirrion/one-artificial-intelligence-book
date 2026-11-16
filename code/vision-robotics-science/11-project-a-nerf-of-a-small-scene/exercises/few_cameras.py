"""Exercise 8: overfitting in the usual sense, from too few pictures: 10 ring cameras against
40, both with the grid and 6,000 steps; PSNR on the training views, on held-out ring views
and from above."""
import _load  # noqa: F401
import numpy as np
from acceptance import check
from roomnerf import cameras, held_out, psnr, render, trained, views

ring = held_out()["ring"]
for low in (40, 10):
    model = trained(grid=True, steps=6000, **({"low": low} if low != 40 else {}))
    cams = cameras(low)
    score = {name: np.mean([psnr(render(model, c, model.grid), v) for c, v in zip(cs, views(cs), strict=True)])
             for name, cs in (("training", cams), ("held-out ring", ring))}
    print(f"{low} cameras: training views {score['training']:.1f} dB, held-out ring "
          f"{score['held-out ring']:.1f} dB, gap {score['training'] - score['held-out ring']:.1f} dB")
    print(f"  from above {check(model, model.seconds)[0]:.1f} dB")
