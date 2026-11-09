import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))

import numpy as np  # noqa: E402
from scipy.optimize import minimize_scalar  # noqa: E402

rng = np.random.default_rng(2)
a = rng.normal(size=(4, 4))
h = a @ a.T + np.eye(4)
x = rng.normal(size=4)
g = h @ x
formula = (g @ g) / (g @ h @ g)
numeric = minimize_scalar(lambda t: 0.5 * (x - t * g) @ h @ (x - t * g)).x
print(f"formula {formula:.6f}   numerical {numeric:.6f}")
new_g = h @ (x - formula * g)
print(f"new gradient . old gradient = {new_g @ g:.1e}")
