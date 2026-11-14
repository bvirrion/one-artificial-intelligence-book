"""Exercise 7: how sure is a reversal rate? The Monte Carlo error of 2,000 draws, and the
spread when the 20 seeds of the grid are themselves resampled."""
import math
import random
import sys
from pathlib import Path
from statistics import mean, stdev

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from flips import accuracy, pool, reversal, tuned  # noqa: E402
from grid import RATES, SEEDS  # noqa: E402

r = reversal("digits", seeds=1, budget=(4, 4))
print(f"digits, one seed: {r:.3f}, Monte Carlo sd {math.sqrt(r * (1 - r) / 2000):.3f}")
outer, rates = random.Random(1), []
for _ in range(40):
    grid_seeds = outer.choices(list(SEEDS), k=20)  # another grid of 20 seeds
    rng, flips = random.Random(0), 0
    items = list(range(pool("digits")))
    ref = sum((1 if m == "B" else -1) * accuracy("digits", m, tuned(
        "digits", m, RATES["digits"], grid_seeds), grid_seeds, items) for m in "AB")
    for _ in range(500):
        it = rng.choices(items, k=len(items))
        a, b = (accuracy("digits", m, tuned("digits", m, RATES["digits"], [s]), [s], it)
                for m, s in zip("AB", rng.choices(grid_seeds, k=2), strict=True))
        flips += (b - a) * ref < 0
    rates.append(flips / 500)
print(f"over 40 resampled grids: mean {mean(rates):.3f}, sd {stdev(rates):.3f}, "
      f"range {min(rates):.3f} to {max(rates):.3f}")
