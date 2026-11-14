"""Exercise 5: A and B run on the same seeds, so the same initial weights and batch order,
against each on its own seeds: the reversal rate on digits."""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from flips import accuracy, pool, reversal, truth, tuned  # noqa: E402
from grid import RATES, SEEDS  # noqa: E402


def paired(seeds, n=2000):
    rng, sign, flips = random.Random(0), 1 if truth("digits") > 0 else -1, 0
    for _ in range(n):
        items = rng.choices(range(pool("digits")), k=pool("digits"))
        s = rng.choices(list(SEEDS), k=seeds)  # one set of seeds for both methods
        a, b = (accuracy("digits", m, tuned("digits", m, RATES["digits"], s), s, items)
                for m in "AB")
        flips += sign * (b - a) < 0
    return flips / n


for s in (1, 5, 20):
    print(f"{s:>2} seeds: own seeds {reversal('digits', seeds=s, budget=(4, 4)):.3f}, "
          f"shared seeds {paired(s):.3f}")
