"""Exercise 8: four tries at a time, the surrogate told its own mean for the ones not yet scored."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s01_objective import objective  # noqa: E402
from s05_loop import bayes_opt, propose  # noqa: E402
from s09_noise_floor import Surrogate  # noqa: E402


def batch_opt(seed, tries=40, size=4):
    rng = np.random.default_rng(seed)
    U = rng.random((8, 4))
    v = np.array([objective(u) for u in U])
    while len(v) < tries:
        Uf, vf = U.copy(), v.copy()
        for _ in range(size):  # the "kriging believer": pretend the mean is what the try will score
            gp = Surrogate(Uf, vf)
            u = propose(gp, Uf, vf, rng)
            Uf, vf = np.vstack([Uf, u]), np.append(vf, gp.predict(u[None])[0])
        U, v = Uf, np.append(v, [objective(u) for u in Uf[len(v):]])
    return v


def compare(seeds=10):
    batch = np.array([np.maximum.accumulate(batch_opt(s)) for s in range(seeds)])
    one = np.array([np.maximum.accumulate(bayes_opt(s, surrogate=Surrogate)[1]) for s in range(seeds)])
    return {m: (round(float(one[:, m - 1].mean()), 4), round(float(batch[:, m - 1].mean()), 4)) for m in (24, 40)}


if __name__ == "__main__":
    for m, (one, batch) in compare().items():
        print(f"{m} tries: one at a time {one}, four at a time {batch}")
