import numpy as np
from gate import pool
from lab.evalstats import holm, mcnemar

old, new = np.array(pool(0)), np.array(pool(1))  # no real change between the two
rng = np.random.default_rng(1)


def p_drop(a, b):  # one-sided McNemar p for a drop
    m = mcnemar(a, b)
    return m.p / 2 if m.b10 > m.b01 else 1.0


def release(m, planted=0.0):
    """m slices of 100 items, the first with a planted drop: flags without and with Holm."""
    pick = rng.permutation(len(old))[:100 * m].reshape(m, 100)
    a, b = old[pick], new[pick].copy()
    right = np.flatnonzero(b[0] == 1)
    b[0, rng.choice(right, round(planted * 100), replace=False)] = 0
    p = [p_drop(a[k], b[k]) for k in range(m)]
    return [x < 0.05 for x in p], holm(p, 0.05)


print("slices  any false alarm: at 0.05 each  with Holm  planted -0.10 caught: alone  Holm")
for m in (1, 3, 7, 12, 24):
    null = [release(m) for _ in range(300)]
    hit = [release(m, 0.10) for _ in range(300)]
    rates = [np.mean([any(f) for f, _ in null]), np.mean([any(h) for _, h in null]),
             np.mean([f[0] for f, _ in hit]), np.mean([h[0] for _, h in hit])]
    print(f"{m:>6}  {rates[0]:>29.2f}  {rates[1]:>9.2f}  {rates[2]:>25.2f}  {rates[3]:>4.2f}")
