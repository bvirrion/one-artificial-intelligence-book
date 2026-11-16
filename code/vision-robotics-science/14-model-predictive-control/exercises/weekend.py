"""Weekend problem: a shuttle on a straight track must stop before the end of the platform,
20 m ahead. It brakes at most 1 m/s^2, is controlled every 0.1 s, and its planner minimises
only the squared braking effort (Q = 0, R = 1, no terminal weight): it coasts until the
constraint makes it brake. Every part of the problem."""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import cartqp  # noqa: E402

cartqp.U_MAX, cartqp.WALL, cartqp.Q, cartqp.R = 1.0, -20.0, np.zeros((2, 2)), np.array([[1.0]])
A, B, P, DT = cartqp.A, cartqp.B, np.zeros((2, 2)), cartqp.DT


def drive(v, H, soft=None, steps=400):
    """Run the planner from 20 m out at speed v: (first failed step or None, furthest, most
    SLSQP iterations in one solve)."""
    x, furthest, most = np.array([0.0, -v]), 0.0, 0
    for k in range(steps):
        out = cartqp.solve(x, H, P, soft=soft)
        if not out.success:
            return k, furthest, most
        most = max(most, out.nit)
        x = A @ x + B[:, 0] * out.x[0]
        furthest = min(furthest, x[0])
        if abs(x[1]) < 1e-3:
            break
    return None, furthest, most


out = cartqp.solve(np.array([-19.81, -1.0]), 2, P)
print(f"part 1: 0.19 m from the end at 1 m/s, two steps: forces {out.x.round(4).tolist()}")
for v in (1.0, 1.5, 2.0, 3.0):
    shortest = next(H for H in range(2, 60) if drive(v, H)[0] is None)
    print(f"part 2: {v} m/s: braking distance {v * v / 2:.3f} m; shortest safe horizon {shortest}; "
          f"ceil(v / (2 a dt)) = {math.ceil(round(v / (2 * DT), 9))}, "
          f"ceil(v / (a dt)) = {math.ceil(round(v / DT, 9))}")
failed, _, _ = drive(2.0, 8)
_, furthest, _ = drive(2.0, 8, soft=1e4)
print(f"part 3: 2 m/s, horizon 8: hard fails at step {failed}; soft (1e4) stops "
      f"{max(0.0, -20.0 - furthest) * 100:.1f} cm past the end")
_, _, most = drive(3.0, 20)
print(f"part 4: 3 m/s, horizon 20: 20 variables, 20 position constraints, 40 bounds; "
      f"the hardest solve took {most} SLSQP iterations")
