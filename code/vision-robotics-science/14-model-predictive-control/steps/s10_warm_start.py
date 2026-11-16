"""Model predictive control of the swing-up with iLQR, planning 60 steps (3 s) ahead at every
50 ms step, for 6 s. Cold: each plan starts from zero torques. Warm: from the previous
plan, shifted by one step, with a zero appended. Iterations per step, and where it ends."""
import numpy as np
from ilqrkit import ilqr
from lab.rl_control import swing
from pendopt import wrap

H = 60
for warm in (False, True):
    x, plan, iterations, total, last = np.array([np.pi, 0.0]), np.zeros(H), [], 0.0, []
    for k in range(120):
        guess = np.r_[plan[1:], 0.0] if warm else np.zeros(H)
        plan, history, _ = ilqr(x, guess, iterations=100)
        iterations.append(len(history) - 1)
        x, reward = swing(x, plan[0])
        total -= float(reward)
        if k >= 100:
            last.append(np.degrees(abs(wrap(x[0]))))
    print(f"{'warm' if warm else 'cold'}: cost {total:6.1f}; iterations per step: mean "
          f"{np.mean(iterations):4.1f}, largest {max(iterations)}")
    print(f"  in the last second, at most {max(last):5.1f} deg from the top")
