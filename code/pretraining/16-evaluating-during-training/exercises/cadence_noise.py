"""Exercise 6: how far apart runs end when they differ only in how often an evaluation draws from the training
generator, against runs that differ only in their seed. Each is 400 updates, scored on all held-out windows."""
import numpy as np
from _step import run

ns = run("s09_rng.py", stop="print(", replace=[
    ("    torch.manual_seed(1)\n", "    torch.manual_seed(SEED)\n"),
    ("g, own = torch.Generator().manual_seed(1),", "g, own = torch.Generator().manual_seed(SEED),"),
    ("    return digest(model), logged\n", "    return digest(model), window_losses(model).mean().item()\n")])
ns["SEED"] = 1
by_cadence = [ns["run"](every, "training")[1] for every in (25, 50, 100, 200)]
by_seed = []
for seed in (1, 2, 3, 4):
    ns["SEED"] = seed
    by_seed.append(ns["run"](100, "its own")[1])
for name, v in (("cadence 25, 50, 100, 200, training generator", by_cadence), ("seeds 1-4, own generator", by_seed)):
    print(f"{name}: " + " ".join(f"{x:.4f}" for x in v) + f"; spread {np.ptp(v):.4f}, sd {np.std(v, ddof=1):.4f}")
