from pathlib import Path

import torch
from lab.flowmatch import ode_sample, ot_couple, straightness
from s01_one_step import RING, fit, quality


def ot_flow():
    """Flow matching on pairs matched by an optimal assignment within each batch of 512."""
    def batches(g):
        x0, noise = RING.sample(512, g), torch.randn(512, 2, generator=g)
        return x0, ot_couple(x0, noise)
    return fit("ot", Path(__file__), batches)


if __name__ == "__main__":
    g = torch.Generator().manual_seed(3)
    x0, noise = RING.sample(512, g), torch.randn(512, 2, generator=g)
    moved = ot_couple(x0, noise)
    for name, z in (("independent", noise), ("matched    ", moved)):
        print(f"{name} pairs: mean squared length {float(((x0 - z) ** 2).sum(1).mean()):.3f}")
    model, noise = ot_flow(), torch.randn(4000, 2, generator=torch.Generator().manual_seed(4))
    print(f"straightness {float(straightness(model, noise).mean()):.4f}")
    for steps in (1, 2, 100):
        x = ode_sample(model, (20000, 2), torch.Generator().manual_seed(1), steps)
        print(f"{steps:3d} step{'s' if steps > 1 else ' '}: {quality(x)}")
