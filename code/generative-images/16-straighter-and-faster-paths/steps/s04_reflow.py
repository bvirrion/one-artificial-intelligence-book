import sys
from pathlib import Path

import torch
from lab.flowmatch import ode_sample, reflow_pairs
from s01_one_step import fit, flow, quality


def reflow(k):
    """The k-th rectified flow, trained on 10,000 (noise, sample) pairs of the flow before."""
    parent = flow() if k == 1 else reflow(k - 1)
    noise, x = reflow_pairs(parent, (10000, 2), torch.Generator().manual_seed(k), steps=100)

    def batches(g):  # the pairs are kept together: this is the new coupling
        i = torch.randint(10000, (512,), generator=g)
        return x[i], noise[i]
    return fit(f"reflow{k}", Path(__file__), batches)


if __name__ == "__main__" and sys.argv[1:2] == ["--train"]:  # the child that trains one
    reflow(int(sys.argv[2].removeprefix("reflow")))
elif __name__ == "__main__":
    for name, model in (("flow    ", flow()), ("reflow 1", reflow(1))):
        for steps in (1, 100):
            x = ode_sample(model, (20000, 2), torch.Generator().manual_seed(1), steps)
            print(f"{name}, {steps:3d} steps: {quality(x)}")
