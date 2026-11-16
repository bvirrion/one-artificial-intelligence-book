"""A block at rest on a 10-degree slope with mu = 0.3. Since tan(10 deg) = 0.18 < 0.3, it
should stay. The smoothed law gives no friction at zero speed, so the block must move to be
held: it creeps at the speed where mu N tanh(v / eps) balances gravity's pull."""
import numpy as np
from s04_friction import MU, slide

SLOPE = np.radians(10)
for eps in (0.1, 0.01, 0.001):
    xs = slide(0.0, eps=eps, dt=1e-4, seconds=60.0, slope=SLOPE)
    creep = eps * np.arctanh(np.tan(SLOPE) / MU)
    print(f"eps {eps:5}: after 60 s the block has crept {-xs[-1] * 100:6.2f} cm down; "
          f"the balance speed {creep * 1000:.3f} mm/s")
