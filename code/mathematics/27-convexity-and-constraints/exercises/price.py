import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))

import numpy as np  # noqa: E402

a = np.array([1.0, 2.0, 3.0])
values = []
for c in (14.0, 14.01):
    k = np.zeros((4, 4))
    k[:3, :3], k[:3, 3], k[3, :3] = 2 * np.eye(3), -a, a
    solution = np.linalg.solve(k, np.array([0.0, 0.0, 0.0, c]))
    x, lam = solution[:3], solution[3]
    print(f"c = {c}: x = {np.round(x, 4)}, lambda = {lam:.4f}, f* = {x @ x:.5f}")
    values.append((x @ x, lam))
print(f"change of f*: {values[1][0] - values[0][0]:.5f}; lambda * 0.01 = {values[0][1] * 0.01:.5f}")
