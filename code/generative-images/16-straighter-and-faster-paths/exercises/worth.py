"""The weekend problem: for each fast method, the flow's Euler calls that match its one-step
share of points on a cluster, and the extra training calls per sampling call removed."""
import _path  # noqa: F401
import torch
from lab.flowmatch import ode_sample, straightness
from lab.toy2d import modes_covered
from s01_one_step import RING, flow
from s04_reflow import reflow
from s07_minibatch_ot import ot_flow
from s08_cd import cd, sample
from s09_ct import ct

FM, PAIRS = 3000 * 512, 10000 * 100
noise = torch.randn(20000, 2, generator=torch.Generator().manual_seed(1))


def share(x):
    return modes_covered(x, RING)["quality"]


base = flow()
calls = (1, 2, 3, 4, 5, 6, 8, 16)
curve = {c: share(ode_sample(base, None, None, c, x_init=noise)) for c in calls}
print("flow, Euler calls -> share on a cluster:",
      ", ".join(f"{c}: {v:.3f}" for c, v in curve.items()))
fast = [("reflow 1", reflow(1), FM + PAIRS), ("reflow 2", reflow(2), 2 * FM + 2 * PAIRS),
        ("minibatch OT", ot_flow(), 0), ("distillation", cd(), 3 * FM),
        ("training", ct(), FM)]
for name, model, extra in fast:
    if name in ("distillation", "training"):
        x, s = sample(model, noise, 1), float("nan")
    else:
        x = ode_sample(model, None, None, 1, x_init=noise)
        s = float(straightness(model, noise[:4000]).mean())
    q = share(x)
    match = min([c for c, v in curve.items() if v >= q], default=None)
    saved = None if match is None else match - 1
    per = f"{extra / saved / 1e6:.2f} M" if saved else "n/a"
    print(f"{name:12s}: straightness {s:.4f}, one-step share {q:.3f}, flow needs {match},"
          f" extra training {extra / 1e6:.2f} M, per call saved {per}")
