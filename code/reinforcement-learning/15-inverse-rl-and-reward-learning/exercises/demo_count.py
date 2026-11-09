"""Exercise 4: fewer and more demonstrations: the recovered weights, and the planner on the two new maps."""
import numpy as np
from _load import load

ns = load("s05_transfer.py")
phi = ns["features"](ns["make_map"](0))
for n in (2, 5, 20, 60):
    starts = np.random.default_rng(0).choice(63, n, replace=False)
    demos = ns["demonstrate"](phi @ ns["TRUE_W"], starts)
    *_, (_, w, _) = ns["maxent_irl"](demos, phi, starts)
    scores = [ns["evaluate"](ns["planner"](ns["features"](ns["make_map"](m)) @ w), ns["make_map"](m)) for m in (1, 2)]
    print(f"{n:2d} demos: w in road units {np.round(w / -w[0], 2)}; on maps 1 and 2: "
          + ", ".join(f"reaches {r:.0%}, return {m:.2f}" for r, m in scores))
