"""Exercise 6: the warm-started iLQR controller of s10 with horizons of 20, 40 and 60 steps
(1, 2 and 3 s): cost over 6 s, iterations per step, and the worst angle in the last second."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from ilqrkit import ilqr  # noqa: E402
from lab.rl_control import swing  # noqa: E402
from pendopt import wrap  # noqa: E402

for H in (20, 40, 60):
    x, plan, iterations, total, last = np.array([np.pi, 0.0]), np.zeros(H), [], 0.0, []
    for k in range(120):
        plan, history, _ = ilqr(x, np.r_[plan[1:], 0.0], iterations=100)
        iterations.append(len(history) - 1)
        x, reward = swing(x, plan[0])
        total -= float(reward)
        if k >= 100:
            last.append(np.degrees(abs(wrap(x[0]))))
    print(f"H = {H}: cost {total:6.1f}; mean iterations {np.mean(iterations):4.1f}; "
          f"last second within {max(last):5.1f} deg")
