"""Simulated: run N + b workers and keep the first N to finish, dropping the b slowest gradients. The step gets shorter;
the batch is no longer the one the schedule chose, and the run is no longer reproducible."""
import numpy as np

rng = np.random.default_rng(0)
N = 1000


def step(backups, trials=500):
    """Mean time until N of N + backups workers have finished, with s03's heavy tail."""
    times = 1 + 0.05 * rng.pareto(2.5, (trials, N + backups))
    return float(np.mean(np.sort(times, axis=1)[:, N - 1]))


for b in (0, 10, 50, 100):
    t = step(b)
    print(f"backups {b:3d}  step {t:.3f}  machines {N + b}  machine-time per useful gradient {t * (N + b) / N:.3f}")
