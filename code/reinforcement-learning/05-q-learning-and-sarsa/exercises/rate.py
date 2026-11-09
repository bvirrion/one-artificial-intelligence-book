"""Exercise: the proved bound for the noiseless update, against the update itself."""
import numpy as np
from common import functions

g = functions("s09_conditions.py", "\n\nSCHEDULES =")
TO, R, END, LIVE, GAMMA, SLIP, optimal = (g[k] for k in ("TO", "R", "END", "LIVE", "GAMMA", "SLIP", "optimal"))
best = optimal(2000)


def expected_update(q):
    each = R + GAMMA * ~END * q.max(axis=1)[TO]
    return ((1 - SLIP) * each + SLIP * each.mean(axis=1, keepdims=True))


print("schedule   sweep  actual error  bound")
for name, schedule in (("1/n", lambda n: 1 / n), ("1/n^0.7", lambda n: n**-0.7)):
    q = np.zeros((48, 4))
    start = np.abs(q[LIVE] - best[LIVE]).max()
    factor = 1.0
    for n in range(1, 10001):
        alpha = schedule(n)
        q[LIVE] += alpha * (expected_update(q)[LIVE] - q[LIVE])
        factor *= 1 - alpha * (1 - GAMMA)
        if n in (100, 1000, 10000):
            error = np.abs(q[LIVE] - best[LIVE]).max()
            print(f"{name:8s} {n:6d}  {error:12.4f}  {start * factor:6.3f}")
