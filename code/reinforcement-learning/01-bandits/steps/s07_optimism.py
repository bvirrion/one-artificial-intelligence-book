import numpy as np


def pull(means, arms, rng):
    """One win or loss for each run."""
    rows = np.arange(len(means))
    return (rng.random(len(means)) < means[rows, arms]).astype(float)


def greedy(estimates, counts, t, rng):
    """The best-looking arm of each run, with ties broken at random."""
    return (estimates + 1e-9 * rng.random(estimates.shape)).argmax(axis=1)


def play(means, choose, pulls, rng, initial=0.0, step=None):
    """Every run pulls `pulls` times. Returns arrays of shape (runs, pulls)."""
    runs, arms = means.shape
    rows = np.arange(runs)
    estimates = np.full((runs, arms), float(initial))
    counts = np.zeros((runs, arms))
    chosen = np.zeros((runs, pulls), dtype=int)
    rewards = np.zeros((runs, pulls))
    for t in range(pulls):
        a = choose(estimates, counts, t, rng)
        r = pull(means, a, rng)
        counts[rows, a] += 1
        size = 1 / counts[rows, a] if step is None else step
        estimates[rows, a] += size * (r - estimates[rows, a])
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
rows = {
    "greedy, from 0": dict(choose=greedy),
    "greedy, from 2, averages": dict(choose=greedy, initial=2.0),
    "greedy, from 2, step 0.1": dict(choose=greedy, initial=2.0, step=0.1),
    "epsilon 0.1": dict(choose=epsilon_greedy(0.1)),
}
print("method                     regret at  50     200    1000")
for name, kw in rows.items():
    choose = kw.pop("choose")
    chosen, _ = play(means, choose, 1000, rng, **kw)
    total = regret(means, chosen)[:, [49, 199, 999]].mean(axis=0)
    print(f"{name:32s} {total[0]:7.1f} {total[1]:7.1f} {total[2]:7.1f}")
