"""Weekend problem: each of five runs of the loop and of random search, its claimed gain and
its fresh-test gain with a paired 95% interval, and the share of the claim that survives."""
import random
import sys
from pathlib import Path

import numpy as np
from lab.evalstats import paired_diff

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from recipes import BASE, accuracy, research, sample, trial  # noqa: E402


def validation(recipe):
    return accuracy(trial(recipe)["val"])


def fresh(best):
    return paired_diff(*[[int(b) for b in trial(r)["test"]] for r in (best, BASE)]).interval


found = {"the loop": [], "random search": []}
for s in range(5):
    found["the loop"].append(research(validation, seed=s)[-1]["best"])
    rng = random.Random(100 + s)
    found["random search"].append(max((sample(rng) for _ in range(300)), key=validation))
for name, bests in found.items():
    claimed = [100 * (validation(b) - validation(BASE)) for b in bests]
    shown = [fresh(b) for b in bests]
    for c, iv in zip(claimed, shown, strict=True):
        print(f"{name:<14} claimed {c:+.1f}, fresh {100 * iv.estimate:+.2f} "
              f"[{100 * iv.low:+.2f}, {100 * iv.high:+.2f}]")
    share = np.mean([iv.estimate for iv in shown]) * 100 / np.mean(claimed)
    print(f"{name:<14} survival share {share:.0%}; runs whose interval excludes 0: "
          f"{sum(iv.low > 0 for iv in shown)} of 5")
