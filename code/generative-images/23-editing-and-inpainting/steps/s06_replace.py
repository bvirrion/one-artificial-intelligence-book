import math

import torch
from lab.diffusion import ddpm_step, guided, q_sample
from lab.scenes import grade
from s01_partial import SCENES, SCHEDULE, captions_to_context, stored, trained
from s02_sdedit import outside

SOME = 32
KNOWN = outside(SCENES, grow=2.0)[:SOME]  # 1 where the pixel is kept: the hole is the object


def inpaint(r=1, scale=3.0, seed=0):
    """Fill the hole under the caption: at every step the known pixels are replaced by the
    original noised to that step. r > 1 resamples: r - 1 times per step, noise x_{k-1} back
    to x_k and take the step again (Lugmayr et al. 2022). -> (images, network calls)."""
    @torch.no_grad()
    def make():
        g, net = torch.Generator().manual_seed(seed), guided(trained(), scale)
        x0, cond = SCENES.images[:SOME] * 2 - 1, captions_to_context(SCENES.captions[:SOME])
        x = torch.randn(x0.shape, generator=g)
        for k in range(SCHEDULE.T, 0, -1):
            for i in range(r):
                x = ddpm_step(net, SCHEDULE, x, k, g, cond, target="v")
                known = x0 if k == 1 else q_sample(SCHEDULE, x0, torch.full((SOME,), k - 1),
                                                   torch.randn(x0.shape, generator=g))
                x = KNOWN * known + (1 - KNOWN) * x
                if i < r - 1:  # back up one step: x_k from x_{k-1}, the forward process
                    beta = float(SCHEDULE.betas[k])
                    x = math.sqrt(1 - beta) * x + math.sqrt(beta) * torch.randn(
                        x.shape, generator=g)
        filled = ((x + 1) / 2).clamp(0, 1)
        return KNOWN * SCENES.images[:SOME] + (1 - KNOWN) * filled  # exact where known
    return stored(("inpaint", r, scale, seed), make), 2 * SCHEDULE.T * r


if __name__ == "__main__":
    images, calls = inpaint()
    scores = grade(images, SCENES.captions[:SOME])
    print(f"hole: {1 - KNOWN.mean():.1%} of the pixels; {calls} network calls per image")
    print(f"pass rate {scores['all']:.3f} (colour {scores['colour']:.3f},"
          f" shape {scores['shape']:.3f}); known pixels kept exactly:"
          f" {bool(((images - SCENES.images[:SOME]) * KNOWN).abs().max() == 0)}")
