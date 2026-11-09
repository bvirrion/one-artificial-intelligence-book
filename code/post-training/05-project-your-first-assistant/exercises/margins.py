"""Exercise 6: how far each row of the accepted model is from its bar, against the width of its interval."""
import math

import numpy as np
from lab.assistant import ROWS, acceptance, assistant
from lab.rl_stats import bootstrap_ci

model, tok = assistant("base")
items = acceptance(model, tok, keep_items=True)["items"]
print(f"{'row':<28} {'value':>5} {'bar':>5} {'n':>4} {'bootstrap':>13} {'rule of three':>14} {'n for +-0.02':>13}")
for name, key, _, bar in ROWS:
    xs = items[key]
    low, high = bootstrap_ci(xs, stat=np.mean, n=2000, seed=0)
    p, n = float(np.mean(xs)), len(xs)
    three = f"{1 - 3 / n:.3f}" if p == 1 else f"{3 / n:.3f}" if p == 0 else "-"
    need = math.ceil((1.96 / 0.02) ** 2 * p * (1 - p)) if 0 < p < 1 else "-"
    print(f"{name:<28} {p:5.2f} {bar:5.2f} {n:4d} [{low:.2f}, {high:.2f}] {three:>14} {need:>13}")
