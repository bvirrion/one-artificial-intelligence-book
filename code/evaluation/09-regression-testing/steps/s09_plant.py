import numpy as np
from gate import pool
from lab.evalstats import mcnemar

old, new = np.array(pool(0)), np.array(pool(1))  # B against itself: churn, no real change
print(f"pool: {len(old)} items; B {old.mean():.3f} at seed 0, {new.mean():.3f} at seed 1")
rng = np.random.default_rng(0)


def caught(n, drop, alpha=0.05 / 7):  # one slice of seven, Holm's first level
    pick = rng.choice(len(old), n, replace=False)
    a, b = old[pick], new[pick].copy()
    right = np.flatnonzero(b == 1)
    b[rng.choice(right, min(len(right), round(drop * n)), replace=False)] = 0  # planted
    m = mcnemar(a, b)
    return m.p < 2 * alpha and m.b10 > m.b01


print("slice size   " + "   ".join(f"planted -{d:.2f}" for d in (0.05, 0.10, 0.20)))
for n in (25, 50, 100, 200, 400, 800):
    rates = [np.mean([caught(n, d) for _ in range(300)]) for d in (0.05, 0.10, 0.20)]
    print(f"{n:>10}   " + "   ".join(f"{r:>13.2f}" for r in rates))
