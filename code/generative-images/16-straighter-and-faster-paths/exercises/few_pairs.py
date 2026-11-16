"""Reflow on 1,000 pairs instead of 10,000: the same training, fewer distinct pairs."""
from pathlib import Path

import _path  # noqa: F401
import torch
from lab.flowmatch import ode_sample, reflow_pairs, straightness
from s01_one_step import fit, flow, quality
from s04_reflow import reflow


def few(n=1000):
    noise, x = reflow_pairs(flow(), (n, 2), torch.Generator().manual_seed(1), steps=100)

    def batches(g):
        i = torch.randint(n, (512,), generator=g)
        return x[i], noise[i]
    return fit(f"reflow1-{n}", Path(__file__), batches)


if __name__ == "__main__":
    model = few()
    noise = torch.randn(20000, 2, generator=torch.Generator().manual_seed(1))
    for name, m in (("10,000 pairs", reflow(1)), (" 1,000 pairs", model)):
        x = ode_sample(m, None, None, 1, x_init=noise)
        s = float(straightness(m, noise[:4000]).mean())
        print(f"{name}: straightness {s:.4f}, one step {quality(x)}")
