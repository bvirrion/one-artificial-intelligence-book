"""iLQR on the same swing-up, from the same start (all torques zero): the cost after each
iteration, when it converges, and where the plan leaves the pendulum."""
import numpy as np
from ilqrkit import ilqr
from pendopt import rollout, wrap

u, history, converged = ilqr([np.pi, 0.0], np.zeros(100), iterations=300)
for it in (0, 1, 2, 5, 10, 20, len(history) - 1):
    print(f"iLQR, iteration {it:2d}: cost {history[it]:6.1f}")
xs, _ = rollout([np.pi, 0.0], u)
print(f"converged: {converged}, after {len(history) - 1} iterations; at 5 s the pendulum is "
      f"{np.degrees(abs(wrap(xs[-1, 0]))):.1f} deg from the top")
print(f"torques at the limit: {np.mean(np.abs(u) >= 2.0):.0%} of the plan")
