"""Exercise 6: the cart-pole's region of attraction under the 10 N limit for three force
weights R, on the grid of s11 (cart still, pole at 0 to 60 degrees, pole speed -3 to 3)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from controlkit import dlqr, linearise  # noqa: E402
from lab.rl_control import X_LIMIT, advance  # noqa: E402

A, B = linearise(lambda x, u: advance(x, u[0]), np.zeros(4), [0.0])
angles, speeds = np.radians(np.arange(0, 61, 1.0)), np.arange(-3, 3.01, 0.1)
for r in (0.01, 0.1, 1.0, 10.0):
    K = dlqr(A, B, np.diag([1.0, 0.1, 10.0, 0.1]), np.array([[r]]))[0]
    x = np.array([[0.0, 0.0, a, w] for a in angles for w in speeds])
    alive = np.ones(len(x), bool)
    for _ in range(500):
        x = advance(x, np.clip(-(x @ K.T)[:, 0], -10.0, 10.0))
        alive &= (np.abs(x[:, 0]) < X_LIMIT) & (np.abs(x[:, 2]) < np.pi / 2)
        x[~alive] = 0.0
    grid = (alive & (np.abs(x[:, 2]) < np.radians(1))).reshape(len(angles), len(speeds))
    still = grid[:, np.argmin(np.abs(speeds))]
    print(f"R = {r:5.2f}: K = {K.round(2).ravel().tolist()}; {grid.mean():.1%} of the grid caught, "
          f"at rest up to {np.degrees(angles[still].max()):.0f} deg")
