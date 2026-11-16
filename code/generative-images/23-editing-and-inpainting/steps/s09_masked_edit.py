import torch
from lab.diffusion import ddim_grid, ddim_step, guided, q_sample
from s01_partial import SCENES, SCHEDULE, captions_to_context, stored, trained
from s02_sdedit import outside, recolour, scores

KEEP = outside(SCENES, grow=2.0)  # the mask: everything but the object and a margin


def masked_edit(captions, k=50, scale=3.0, seed=0):
    """SDEdit from step k with the pixels outside the mask replaced, at every step, by the
    original noised to that step with the same noise; at the end, by the original."""
    @torch.no_grad()
    def make():
        g, net = torch.Generator().manual_seed(seed), guided(trained(), scale)
        x0, cond = SCENES.images * 2 - 1, captions_to_context(captions)
        noise = torch.randn(x0.shape, generator=g)
        x = q_sample(SCHEDULE, x0, torch.full((len(x0),), k), noise)
        grid = ddim_grid(SCHEDULE.T, k, k) + [0]
        for k_now, k_prev in zip(grid[:-1], grid[1:], strict=True):
            x = ddim_step(net, SCHEDULE, x, k_now, k_prev, g, cond, target="v")
            known = x0 if k_prev == 0 else q_sample(
                SCHEDULE, x0, torch.full((len(x0),), k_prev), noise)
            x = KEEP * known + (1 - KEEP) * x
        return KEEP * SCENES.images + (1 - KEEP) * ((x + 1) / 2).clamp(0, 1)
    return stored(("masked", captions, k, scale, seed), make)


if __name__ == "__main__":
    captions, target = recolour(SCENES)
    keep = outside(SCENES)
    for k in (30, 50, 70):
        images = masked_edit(captions, k)
        result = scores(images, captions, target, keep)
        print(f"masked, step {k}: new colour {result[0]:.3f}, caption {result[1]:.3f},"
              f" change outside {result[2]:.3f}, from exact {result[3]:.3f}")
        largest = ((images - SCENES.images) * KEEP).abs().max()
        print(f"  largest change outside the mask: {largest}")
