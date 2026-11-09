"""Exercise 2 and a failure: the model's visitation counted from the starts without dividing by their number."""
import numpy as np
from _load import load

ns = load("s04_maxent.py", [("d[0] = np.bincount(starts, minlength=SIZE * SIZE) / len(starts)",
                             "d[0] = np.bincount(starts, minlength=SIZE * SIZE)")])
phi = ns["features"](ns["make_map"](0))
starts = np.random.default_rng(0).choice(63, 20, replace=False)
demos = ns["demonstrate"](phi @ ns["TRUE_W"], starts)
for i, w, gap in ns["maxent_irl"](demos, phi, starts):
    print(f"step {i:4d}: w {np.round(w, 2)}, gap {np.round(gap, 3)}")
