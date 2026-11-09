import numpy as np


def pull(means, arms, rng):
    """One win or loss for each run."""
    rows = np.arange(len(means))
    return (rng.random(len(means)) < means[rows, arms]).astype(float)


def greedy(estimates, counts, t, rng):
    """The best-looking arm of each run, with ties broken at random."""
    return (estimates + 1e-9 * rng.random(estimates.shape)).argmax(axis=1)


def play(means, choose, pulls, rng):
    """Every run pulls `pulls` times. Returns arrays of shape (runs, pulls)."""
    runs, arms = means.shape
    rows = np.arange(runs)
    estimates, counts = np.zeros((runs, arms)), np.zeros((runs, arms))
    chosen = np.zeros((runs, pulls), dtype=int)
    rewards = np.zeros((runs, pulls))
    for t in range(pulls):
        a = choose(estimates, counts, t, rng)
        r = pull(means, a, rng)
        counts[rows, a] += 1
        estimates[rows, a] += (r - estimates[rows, a]) / counts[rows, a]
        chosen[:, t], rewards[:, t] = a, r
    return chosen, rewards


def regret(means, chosen):
    """Cumulative regret: what each pull gave up, in expectation, summed."""
    rows = np.arange(len(means))[:, None]
    gaps = means.max(axis=1, keepdims=True) - means[rows, chosen]
    return gaps.cumsum(axis=1)


def epsilon_greedy(epsilon):
    def choose(estimates, counts, t, rng):
        a = greedy(estimates, counts, t, rng)
        explore = rng.random(len(a)) < epsilon
        a[explore] = rng.integers(estimates.shape[1], size=explore.sum())
        return a
    return choose


rng = np.random.default_rng(1)
means = rng.uniform(0.0, 1.0, size=(2000, 10))
print("epsilon   regret at 1000   at 10000   per pull, last 5000")
for eps in (0.0, 0.01, 0.1):
    chosen, _ = play(means, epsilon_greedy(eps), 10_000, rng)
    total = regret(means, chosen)[:, [999, 4999, 9999]].mean(axis=0)
    slope = (total[2] - total[1]) / 5000
    print(f"{eps:7.2f} {total[0]:16.1f} {total[2]:10.1f} {slope:21.4f}")

stream = (np.random.default_rng(2).random(100_000) < 0.3).astype(float)
running = 0.0
for n, r in enumerate(stream, start=1):
    running += (r - running) / n
print(f"running mean {running:.6f}, stored mean {stream.mean():.6f}, "
      f"difference {abs(running - stream.mean()):.1e}")
