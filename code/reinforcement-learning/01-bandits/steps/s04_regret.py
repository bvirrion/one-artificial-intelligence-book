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
    totals, counts = np.zeros((runs, arms)), np.zeros((runs, arms))
    chosen = np.zeros((runs, pulls), dtype=int)
    rewards = np.zeros((runs, pulls))
    for t in range(pulls):
        estimates = totals / np.maximum(counts, 1)
        a = choose(estimates, counts, t, rng)
        r = pull(means, a, rng)
        totals[rows, a] += r
        counts[rows, a] += 1
        chosen[:, t], rewards[:, t] = a, r
    return chosen, rewards


def regret(means, chosen):
    """Cumulative regret: what each pull gave up, in expectation, summed."""
    rows = np.arange(len(means))[:, None]
    gaps = means.max(axis=1, keepdims=True) - means[rows, chosen]
    return gaps.cumsum(axis=1)


rng = np.random.default_rng(1)
means = rng.uniform(0.0, 1.0, size=(2000, 10))
chosen, rewards = play(means, greedy, 1000, rng)
best = means.argmax(axis=1)
on_best = chosen == best[:, None]
print(f"random arm, per pull:      {means.mean():.3f}")
print(f"greedy, last 100 pulls:    {rewards[:, -100:].mean():.3f}")
print(f"best arm, per pull:        {means.max(axis=1).mean():.3f}")
print(f"on the best arm at the end: {on_best[:, -1].mean():.3f} of runs")
print(f"best arm never pulled:      {(on_best.sum(axis=1) == 0).mean():.3f} of runs")

total = regret(means, chosen)
for n in (10, 100, 1000):
    print(f"regret after {n:4d} pulls: {total[:, n - 1].mean():7.2f}")
