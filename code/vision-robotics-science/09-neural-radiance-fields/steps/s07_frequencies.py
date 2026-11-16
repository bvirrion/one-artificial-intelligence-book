"""How many frequencies? L = 0, 2, 6 and 10: PSNR on the 20 training views and on the 5
held-out views."""
import numpy as np
from nerf import cameras, psnr, render, trained, views

sets = {"training": cameras(), "held-out": cameras(held_out=True)}
truth = {name: views(cams) for name, cams in sets.items()}
for L in (0, 2, 6, 10):
    model = trained(L=L)
    score = {name: np.mean([psnr(render(model, c), v)
                            for c, v in zip(cams, truth[name], strict=True)])
             for name, cams in sets.items()}
    print(f"L = {L:2d}: {3 + 6 * L:2d} inputs; PSNR training {score['training']:.1f} dB,"
          f" held-out {score['held-out']:.1f} dB")
