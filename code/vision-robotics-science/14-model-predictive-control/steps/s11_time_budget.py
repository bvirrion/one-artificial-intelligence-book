"""The time budget: the controller has 50 ms per step. First, what an iLQR iteration of a
60-step plan costs on this machine. Then the warm-started controller of s10 under a cap of
1, 2 or 3 iterations per step, and with no cap: while a long solve runs, the pendulum keeps
the last torque, three iterations to a period (FIT), and the new plan arrives late."""
import math
import time

import numpy as np
from ilqrkit import ilqr
from lab.rl_control import swing
from pendopt import wrap

H, FIT = 60, 3
start = time.perf_counter()
_, history, _ = ilqr(np.array([np.pi, 0.0]), np.zeros(H), iterations=20)
per = (time.perf_counter() - start) / (len(history) - 1)
print(f"one iLQR iteration: {per * 1000:.1f} ms; {50e-3 / per:.1f} fit in a 50 ms period")
for cap in (1, 2, 3, None):
    x, plan, held = np.array([np.pi, 0.0]), np.zeros(H), 0.0
    total, k, last, overrun = 0.0, 0, [], 0
    while k < 120:
        plan, history, _ = ilqr(x, np.r_[plan[1:], 0.0], iterations=cap or 100)
        late = max(0, math.ceil((len(history) - 1) / FIT) - 1)
        overrun = max(overrun, late)
        for torque in [held] * late + [plan[0]]:
            x, reward = swing(x, torque)
            total, k = total - float(reward), k + 1
            if k > 100:
                last.append(np.degrees(abs(wrap(x[0]))))
        held = plan[0]
    print(f"cap {cap or 'none'}: cost {total:6.1f}; longest overrun {overrun:2d} periods; "
          f"last second within {max(last):5.1f} deg")
