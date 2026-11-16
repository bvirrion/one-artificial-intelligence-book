"""Exercise 7: how much the final state of the 100-step swing-up depends on each torque, along
collocation's optimal plan: the norm of d x_100 / d u_k, a product of the step's Jacobians."""
import contextlib
import io
import runpy
import sys
from pathlib import Path

import numpy as np

STEPS = Path(__file__).resolve().parents[1] / "steps"
sys.path.insert(0, str(STEPS))
from pendopt import derivatives, rollout  # noqa: E402

with contextlib.redirect_stdout(io.StringIO()):
    u = runpy.run_path(str(STEPS / "s09_collocation.py"), run_name="exercise")["out"].x[200:]
xs, _ = rollout([np.pi, 0.0], u)
grow = np.eye(2)
norms = {}
for k in reversed(range(100)):
    fx, fu, _, _ = derivatives(xs[k])
    norms[k] = np.linalg.norm(grow @ fu)
    grow = grow @ fx
for k in (0, 20, 40, 60, 80, 99):
    print(f"torque {k:2d}: |d x_100 / d u| = {norms[k]:9.3f}")
print(f"largest singular value of d x_100 / d x_0: {np.linalg.svd(grow, compute_uv=False)[0]:.1f}")
