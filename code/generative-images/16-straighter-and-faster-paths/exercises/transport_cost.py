"""The mean squared distance between the two ends of a pair, for each coupling: independent,
the flow's, the reflows', the minibatch optimal transport flow's."""
import _path  # noqa: F401
import torch
from lab.flowmatch import ode_sample
from s01_one_step import RING, flow
from s04_reflow import reflow
from s07_minibatch_ot import ot_flow

noise = torch.randn(20000, 2, generator=torch.Generator().manual_seed(1))
data = RING.sample(20000, torch.Generator().manual_seed(2))
print(f"independent : {float(((noise - data) ** 2).sum(1).mean()):.3f}")
for name, m in (("flow", flow()), ("reflow 1", reflow(1)), ("reflow 2", reflow(2)),
                ("minibatch OT", ot_flow())):
    x = ode_sample(m, None, None, 100, x_init=noise)
    print(f"{name:12s}: {float(((noise - x) ** 2).sum(1).mean()):.3f}")
