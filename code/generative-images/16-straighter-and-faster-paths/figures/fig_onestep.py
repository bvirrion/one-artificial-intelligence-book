"""1,000 one-step samples from the same noise: the flow, the second reflow, the minibatch
optimal-transport flow and the two consistency models."""
import csv

import torch
from _common import OUT
from lab.flowmatch import ode_sample
from s01_one_step import flow
from s04_reflow import reflow
from s07_minibatch_ot import ot_flow
from s08_cd import cd, sample
from s09_ct import ct

noise = torch.randn(1000, 2, generator=torch.Generator().manual_seed(1))
xs = [ode_sample(m, None, None, 1, x_init=noise) for m in (flow(), reflow(2), ot_flow())]
xs += [sample(m, noise, 1) for m in (cd(), ct())]
with open(OUT / "onestep.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow([f"{a}{k}" for k in "frodc" for a in "xy"])
    for i in range(1000):
        w.writerow([f"{v:.4f}" for x in xs for v in x[i]])
print("written")
