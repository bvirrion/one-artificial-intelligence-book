"""Simulated: a synchronous step lasts as long as its slowest worker. Each worker takes 1 unit plus a random delay, from
a light tail or a heavy one; the step takes the maximum over N workers."""
import numpy as np

rng = np.random.default_rng(0)
TAILS = {
    "light": lambda size: rng.exponential(0.05, size),  # exponential, mean 0.05
    "heavy": lambda size: 0.05 * (rng.pareto(2.5, size)),  # Pareto, alpha 2.5: rare long delays
    "stall": lambda size: np.where(rng.random(size) < 1e-3, 1.0, 0.0),  # one draw in a thousand stalls for 1 unit
}


def step_time(tail, n, trials=2000):
    """The mean of the maximum of n draws, over many steps."""
    return float(np.mean([1 + TAILS[tail](n).max() for _ in range(trials)]))


print("workers  " + "".join(f"{t:>8}" for t in TAILS))
for n in (1, 10, 100, 1000, 10000):
    trials = 2000 if n < 10000 else 300
    print(f"{n:7d}  " + "".join(f"{step_time(t, n, trials):8.3f}" for t in TAILS))
