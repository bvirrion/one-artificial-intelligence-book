"""Q and R: the trade between motion and effort. The cart-pole's LQR with Q fixed and three
force weights R, on the same 100 starts as s10: how many it holds, the largest force asked
for, and the cost and effort over the starts all three hold."""
import numpy as np
from controlkit import dlqr, linearise
from lab.rl_control import FORCE, advance, fallen

A, B = linearise(lambda x, u: advance(x, u[0]), np.zeros(4), [0.0])
Q = np.diag([1.0, 0.1, 10.0, 0.1])
starts = np.random.default_rng(13).uniform(-1, 1, (100, 4)) * [1.0, 0.5, 0.15, 0.5]
runs = {}
for r in (0.01, 0.1, 1.0):
    K = dlqr(A, B, Q, np.array([[r]]))[0]
    rows = []
    for start in starts:
        x, cost, work, peak = start.copy(), 0.0, 0.0, 0.0
        for _ in range(500):
            asked = float((-K @ x)[0])
            u = float(np.clip(asked, -FORCE, FORCE))
            x, cost, work = advance(x, u), cost + x @ Q @ x, work + u * u
            peak = max(peak, abs(asked))
            if fallen(x):
                break
        rows.append((not fallen(x), cost, work, peak))
    runs[r] = np.array(rows)
both = np.all([runs[r][:, 0] for r in runs], axis=0).astype(bool)
for r, rows in runs.items():
    print(f"R = {r:4.2f}: holds {int(rows[:, 0].sum()):3d} of 100; largest force asked "
          f"{rows[:, 3].max():4.1f} N")
    print(f"  on the {both.sum()} starts all three hold: cost {rows[both, 1].mean():4.1f}, "
          f"effort {rows[both, 2].mean():3.0f} N^2")
