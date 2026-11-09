import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))

import numpy as np  # noqa: E402
import s07_kkt  # noqa: E402

for budget in (2.0, 4.0):
    s07_kkt.b[0] = budget
    for active, v, mu in s07_kkt.kkt():
        names = [s07_kkt.NAMES[i] for i in active]
        print(f"budget {budget}: active {names}, point {np.round(v, 4)}, mu {np.round(mu, 4)}")
for budget in np.arange(2.0, 3.51, 0.25):
    s07_kkt.b[0] = budget
    active, v, mu = s07_kkt.kkt()[0]
    print(f"budget {budget:.2f}: point {np.round(v, 4)}, mu for the budget {mu[0] if active == (0,) else 0.0:.4f}")
