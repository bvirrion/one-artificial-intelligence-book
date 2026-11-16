"""The problem: the stock level that minimises the expected cost of a day's shortage and
leftovers, against the newsvendor ratio. Every quantile model of the chapter is read from
the cache (fitted once by the steps); costs are dollars a series-day."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from demand import ACTUAL, forecasts  # noqa: E402

LEVELS = (0.5, 0.6, 0.7, 0.75, 0.8, 0.9, 0.95)
Q = {a: np.round(forecasts("gbm", ids=True, objective="quantile", alpha=a)[0])
     for a in LEVELS}


def cost(order, short, left):
    return (short * np.maximum(ACTUAL - order, 0) + left * np.maximum(order - ACTUAL, 0)).mean()


print("Part I: share of series-days at or below each quantile forecast")
print("  " + "  ".join(f"{a}: {np.mean(ACTUAL <= Q[a]):.3f}" for a in LEVELS))
print("Part II: expected cost by level stocked, for three prices of a shortage ($1 a leftover)")
for short in (1.0, 3.0, 9.0):
    ratio = short / (short + 1.0)
    costs = {a: cost(Q[a], short, 1.0) for a in LEVELS}
    best = min(costs, key=costs.get)
    print(f"  shortage ${short:.0f}, newsvendor ratio {ratio:.2f}: " +
          " ".join(f"{a} {c:.3f}" for a, c in costs.items()) + f"; cheapest {best}")
print("Part III: pinball loss of each level's forecast, scored at 0.75")
pin = {a: np.mean(np.maximum(0.75 * (ACTUAL - Q[a]), -0.25 * (ACTUAL - Q[a])))
       for a in LEVELS}
print("  " + " ".join(f"{a} {v:.4f}" for a, v in pin.items()) +
      f"; four times it at 0.75 is the cost at $3: {4 * pin[0.75]:.3f}")
