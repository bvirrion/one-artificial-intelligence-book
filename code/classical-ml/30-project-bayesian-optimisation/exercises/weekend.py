"""Weekend problem: the last tuner. Regret against random search at 10, 25 and 40 tries with paired seeds; the
number of ignored coordinates at which the loop falls behind; the cost of a try below which it is not worth it."""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s01_objective import objective  # noqa: E402
from s05_loop import bayes_opt, propose  # noqa: E402
from s06_compare import curves  # noqa: E402
from s09_noise_floor import Surrogate  # noqa: E402
from s12_irrelevant import draw  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from random_needs import needs  # noqa: E402

MARKS = (10, 25, 40)


def regret():
    """Mean regret of each search against the best score any of the 20 runs found, and their ratio."""
    rs, bo = curves()
    top = max(rs.max(), bo.max())
    out = {}
    for m in MARKS:
        r, b = top - rs[:, m - 1], top - bo[:, m - 1]
        out[m] = (round(float(r.mean()), 4), round(float(b.mean()), 4), round(float(b.mean() / r.mean()), 2),
                  int(np.sum(bo[:, m - 1] > rs[:, m - 1])), int(np.sum(bo[:, m - 1] < rs[:, m - 1])))
    return round(float(top), 4), out


def by_dimension(dims=(20, 100, 400), seeds=10):
    """The loop's mean best at 25 and 40 tries with ignored coordinates; random search is the same at every size."""
    rs, _ = curves()
    out = {"random": (round(float(rs[:, 24].mean()), 4), round(float(rs[:, 39].mean()), 4))}
    for dim in dims:
        best = np.array([np.maximum.accumulate(bayes_opt(s, U0=draw(s, 8, dim), surrogate=Surrogate)[1])
                         for s in range(seeds)])
        out[dim] = (round(float(best[:, 24].mean()), 4), round(float(best[:, 39].mean()), 4))
    return out


def overhead(seed=0):
    """Seconds spent on the surrogate over the 32 proposals of one run; measured, so it varies by machine."""
    rng = np.random.default_rng(seed)
    U = rng.random((8, 4))
    v = np.array([objective(u) for u in U])
    spent = 0.0
    while len(v) < 40:
        start = time.perf_counter()
        u = propose(Surrogate(U, v), U, v, rng)
        spent += time.perf_counter() - start
        U, v = np.vstack([U, u]), np.append(v, objective(u))
    return spent


if __name__ == "__main__":
    top, rows = regret()
    print(f"best score any run found: {top}")
    for m, (r, b, ratio, ahead, behind) in rows.items():
        print(f"{m} tries: mean regret random {r}, Bayesian {b}; ratio {ratio}; loop ahead {ahead}, behind {behind}")
    for k, row in by_dimension().items():
        print(f"{k}: mean best at 25 and 40 tries {row}")
    spent = overhead()
    print(f"surrogate time over 32 proposals: {spent:.2f} s (this machine)")
    n = needs()[0.9161][2]
    print(f"random search needs {n} tries to match 40: the loop is worth it above"
          f" {spent / (n - 40) * 1000:.1f} ms a try")
