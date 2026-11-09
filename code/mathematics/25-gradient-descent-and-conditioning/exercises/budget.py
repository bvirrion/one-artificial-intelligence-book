"""Weekend problem: the budget of a bowl."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s01_update import bowl, descend  # noqa: E402

eps = 1e-8
for k in (10, 100, 1000):
    f, grad = bowl(k)
    counts = []
    for start in ([1.0, 0.0], [1.0, 1.0]):
        loss = f(descend(grad, start, 1 / k, 20 * k))
        counts.append(int(np.argmax(loss < eps * loss[0])))
    exact = np.log(1 / eps) / (-2 * np.log(1 - 1 / k))
    print(f"k = {k:>4}: from (1, 0) {counts[0]:>5}, from (1, 1) {counts[1]:>5}   "
          f"ln(1/eps) / (-2 ln(1 - 1/k)) = {exact:8.1f}   "
          f"(k/2) ln(1/eps) = {k / 2 * np.log(1 / eps):8.1f}")
    best = f(descend(grad, [1.0, 1.0], 2 / (k + 1), 20 * k))
    print(f"          at 2/(k+1): {int(np.argmax(best < eps * best[0])):>5}   "
          f"(k/4) ln(1/eps) = {k / 4 * np.log(1 / eps):8.1f}")
sds = np.array([0.1, 1.0, 100.0])
k = (sds.max() / sds.min()) ** 2
print(f"features with standard deviations {sds}: k = {k:.0f}, budget {k / 2 * np.log(1 / eps):.3g} steps")
