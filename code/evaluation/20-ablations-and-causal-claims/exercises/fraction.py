"""Exercise 7: half of the factorial, the 8 recipes whose four signs multiply to +1; each
effect estimated from them against the full factorial's."""
import itertools
import sys
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from ablate import PARTS, corners, runs  # noqa: E402


def effect(cells, term):
    """Mean of the runs where the term's sign is +1 minus where it is -1."""
    plus, minus = [], []
    for c, r in cells:
        sign = 1
        for p in term:
            sign *= 2 * c[p] - 1
        (plus if sign > 0 else minus).append(mean(r))
    return mean(plus) - mean(minus)


cells = [(c, runs(c)) for c in corners()]
half = [(c, r) for c, r in cells if (-1) ** sum(1 - c[p] for p in PARTS) > 0]
terms = [(p,) for p in PARTS] + list(itertools.combinations(PARTS, 2))
print(f"{'term':<18}{'all 16':>8}{'half':>8}")
for t in terms:
    print(f"{' x '.join(t):<18}{effect(cells, t):>+8.2f}{effect(half, t):>+8.2f}")
print(f"recipes in the half: {len(half)}, runs {10 * len(half)}")
