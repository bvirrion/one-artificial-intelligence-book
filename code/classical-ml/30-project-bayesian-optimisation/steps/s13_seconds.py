import time

import numpy as np
from s01_objective import cv_auc, settings
from s05_loop import propose
from s09_noise_floor import Surrogate


def bowl(U):
    """A cheap smooth objective, best at 0.3 on each of the first four coordinates: microseconds a try."""
    return -((np.atleast_2d(U)[:, :4] - 0.3) ** 2).sum(1)


def rastrigin(U):
    """A cheap rugged one: Rastrigin's function, maximum 0 at the centre, a local maximum near every integer x."""
    x = -5.12 + 10.24 * np.atleast_2d(U)[:, :4]
    return -(40 + (x**2 - 10 * np.cos(2 * np.pi * x)).sum(1))


def race(f, seconds, seed=0):
    """Tries made and best found within a wall-clock budget: random search, then the loop."""
    rng = np.random.default_rng(seed)
    start, scores = time.perf_counter(), []
    while time.perf_counter() - start < seconds:
        scores.append(f(rng.random((1, 4)))[0])
    rng = np.random.default_rng(seed)
    U = rng.random((8, 4))
    v = f(U)
    start = time.perf_counter()
    while time.perf_counter() - start < seconds:
        u = propose(Surrogate(U, v), U, v, rng)
        U, v = np.vstack([U, u]), np.append(v, f(u))
    return len(scores), max(scores), len(v), v.max(), max(scores[:len(v)])


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    times = []
    for u in rng.random((5, 4)):
        start = time.perf_counter()
        cv_auc(settings(u))
        times.append(time.perf_counter() - start)
    print(f"one try of the XGBoost objective: {np.median(times):.3f} s (median of 5)")
    for n in (10, 40, 100, 200, 400):
        U = rng.random((n, 4))
        v = bowl(U)
        start = time.perf_counter()
        propose(Surrogate(U, v), U, v, rng)
        print(f"one proposal with {n:3d} tries behind it: {time.perf_counter() - start:.3f} s")
    print("one second each   random: tries   best        the loop: tries   best        random at the loop's tries")
    for name, f in (("bowl", bowl), ("Rastrigin", rastrigin)):
        n, rs, m, bo, rs_m = race(f, 1.0)
        print(f"{name:16s}  {n:15d}   {rs:9.2e}   {m:15d}   {bo:9.2e}   {rs_m:9.2e}")
