"""A rate above 2 / (largest curvature)."""
import numpy as np
from s01_update import bowl, descend

f, grad = bowl(10)
with np.errstate(over="ignore", invalid="ignore"):
    path = descend(grad, [10.0, 1.0], 0.25, 4_000)
    loss = f(path)
for t in (0, 1, 2, 10, 100, 1000):
    print(f"step {t:>4}: f = {loss[t]:.4g}")
print("first inf at step", np.flatnonzero(np.isinf(loss))[0], "  first nan at step", np.flatnonzero(np.isnan(loss))[0])
