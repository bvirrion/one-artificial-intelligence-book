"""Exercise 8: an honest estimate for an actively trained model: a random audit sample from the rest of the pool."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s01_curve import digits, fit  # noqa: E402
from s08_active import run  # noqa: E402
from s09_strategies import margin  # noqa: E402


def audit(size=100, seeds=10):
    (Xp, yp), (Xt, yt) = digits()
    rows = []
    for s in range(seeds):
        chosen = run(Xp, yp, Xt, yt, margin, s)[1]
        model = fit(Xp[chosen], yp[chosen])
        rest = np.setdiff1d(np.arange(len(yp)), chosen)
        sample = np.random.default_rng(1000 + s).choice(rest, size, replace=False)
        rows.append((model.score(Xp[sample], yp[sample]), model.score(Xt, yt)))
    rows = np.array(rows)
    return {"audit": round(float(rows[:, 0].mean()), 3), "test": round(float(rows[:, 1].mean()), 3),
            "largest_gap": round(float(np.abs(rows[:, 0] - rows[:, 1]).max()), 3),
            "hoeffding": round(float(np.sqrt(np.log(40) / (2 * size))), 3)}


if __name__ == "__main__":
    print(audit())
