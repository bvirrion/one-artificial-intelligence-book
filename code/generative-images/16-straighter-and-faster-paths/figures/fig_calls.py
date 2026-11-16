"""Sliced Wasserstein distance to the ring against sampling calls: four flows by Euler at
1 to 128 calls, the two consistency models at 1 and 2 calls."""
import csv

import torch
from _common import OUT
from lab.flowmatch import ode_sample
from lab.genmetrics import sliced_wasserstein
from s01_one_step import RING, flow
from s04_reflow import reflow
from s07_minibatch_ot import ot_flow
from s08_cd import cd, sample
from s09_ct import ct

data = RING.sample(20000, torch.Generator().manual_seed(99))
noise = torch.randn(20000, 2, generator=torch.Generator().manual_seed(1))


def sw(x):
    return sliced_wasserstein(x, data, torch.Generator().manual_seed(7))


flows = [flow(), reflow(1), reflow(2), ot_flow()]
with open(OUT / "calls_flows.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["calls", "flow", "reflow1", "reflow2", "ot"])
    for calls in (1, 2, 4, 8, 16, 32, 64, 128):
        w.writerow([calls] + [f"{sw(ode_sample(m, None, None, calls, x_init=noise)):.4f}"
                              for m in flows])
models = [cd(), ct()]
with open(OUT / "calls_cm.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["calls", "cd", "ct", "data"])
    other = sw(RING.sample(20000, torch.Generator().manual_seed(2)))
    for calls in (1, 2):
        w.writerow([calls] + [f"{sw(sample(m, noise, calls)):.4f}" for m in models]
                   + [f"{other:.4f}"])
print("written")
