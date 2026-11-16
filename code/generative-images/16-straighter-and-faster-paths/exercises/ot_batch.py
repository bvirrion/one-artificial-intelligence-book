"""Minibatch optimal transport within groups of 8, 64 and 512 of the same batches of 512."""
import sys
from pathlib import Path

import _path  # noqa: F401
import torch
from lab.flowmatch import ode_sample, ot_couple, straightness
from s01_one_step import RING, fit, quality


def grouped(size):
    def batches(g):
        x0, noise = RING.sample(512, g), torch.randn(512, 2, generator=g)
        pairs = zip(x0.split(size), noise.split(size), strict=True)
        parts = [ot_couple(a, b) for a, b in pairs]
        return x0, torch.cat(parts)
    return fit(f"ot-{size}", Path(__file__), batches)


if __name__ == "__main__" and sys.argv[1:2] == ["--train"]:
    grouped(int(sys.argv[2].removeprefix("ot-")))
elif __name__ == "__main__":
    noise = torch.randn(20000, 2, generator=torch.Generator().manual_seed(1))
    for size in (8, 64, 512):
        model = grouped(size)
        s = float(straightness(model, noise[:4000]).mean())
        x = ode_sample(model, None, None, 1, x_init=noise)
        print(f"groups of {size:3d}: straightness {s:.4f}, one step {quality(x)}")
