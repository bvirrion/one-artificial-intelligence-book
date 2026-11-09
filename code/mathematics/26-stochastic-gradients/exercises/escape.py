import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))

import numpy as np  # noqa: E402

rng = np.random.default_rng(11)
half = rng.normal(size=500)
c = np.ravel(np.column_stack([half, -half]))
s = c.std()
for eta in (0.003, 0.01, 0.03):
    times = []
    for seed in range(200):
        run, w, t = np.random.default_rng(seed), 0.0, 0
        while abs(w) < 0.5:
            w, t = w - eta * (4 * w ** 3 - 4 * w + c[run.integers(len(c))]), t + 1
        times.append(t)
    guess = np.log(0.5 * np.sqrt(8 / eta) / s) / np.log(1 + 4 * eta)
    print(f"rate {eta:<5}: median steps to |w| > 0.5 {np.median(times):6.0f}   linear guess {guess:6.0f}   "
          f"median times rate {np.median(times) * eta:.2f}")
