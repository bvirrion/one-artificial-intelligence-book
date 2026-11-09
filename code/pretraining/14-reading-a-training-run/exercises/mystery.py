"""The weekend problem's run: a G2 log in numbers, every 100 updates, beside the band of five healthy runs. The
mystery run has a fault that its log does not name; the rate is not logged."""
import math

import numpy as np
from _g2 import PEAK, run


def hand_cosine(step, steps, total=600):
    """A schedule written by hand: warmup, then a cosine over total updates, with nothing to stop it at total."""
    if step < 50:
        return PEAK * (step + 1) / 50
    return PEAK / 10 + (PEAK - PEAK / 10) * 0.5 * (1 + math.cos(math.pi * (step - 50) / (total - 50)))


healthy = [run(f"mystery_seed{s}", seed=s) for s in range(1, 6)]
odd = run("mystery_run", seed=6, schedule=hand_cosine)
print("updates     mean loss   healthy band       norm   healthy band     ratio     healthy band")
for a in range(0, 1000, 100):
    s = slice(a, a + 100)
    cells = []
    for key, fmt in (("loss", ".3f"), ("norm", ".3f"), ("ratio", ".1e")):
        stat = np.mean if key == "loss" else np.median
        h = [stat(log[key][s]) for log in healthy]
        cells.append(f"{stat(odd[key][s]):>9{fmt}}  {min(h):{fmt}}-{max(h):{fmt}}")
    print(f"{a + 1:4d}-{a + 100:<5d}" + "".join(cells))
