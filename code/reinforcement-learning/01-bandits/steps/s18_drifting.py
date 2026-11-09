import numpy as np


def pull(means, arms, rng):
    """One win or loss for each run."""
    rows = np.arange(len(means))
    return (rng.random(len(means)) < means[rows, arms]).astype(float)


def greedy(estimates, counts, t, rng):
    """The best-looking arm of each run, with ties broken at random."""
    return (estimates + 1e-9 * rng.random(estimates.shape)).argmax(axis=1)


def play(means, choose, pulls, rng, initial=0.0, step=None, change=None):
    """As before, with arms that can change. Returns regret per pull, (runs, pulls)."""
    runs, arms = means.shape
    rows = np.arange(runs)
    estimates = np.full((runs, arms), float(initial))
    counts = np.zeros((runs, arms))
    gaps = np.zeros((runs, pulls))
    for t in range(pulls):
        a = choose(estimates, counts, t, rng)
        r = pull(means, a, rng)
        gaps[:, t] = means.max(axis=1) - means[rows, a]
        counts[rows, a] += 1
        size = 1 / counts[rows, a] if step is None else step
        estimates[rows, a] += size * (r - estimates[rows, a])
        if change is not None:
            means = change(means, t, rng)
    return gaps


def epsilon_greedy(epsilon):
    def choose(estimates, counts, t, rng):
        a = greedy(estimates, counts, t, rng)
        explore = rng.random(len(a)) < epsilon
        a[explore] = rng.integers(estimates.shape[1], size=explore.sum())
        return a
    return choose


def ucb1(estimates, counts, t, rng):
    """Pull each arm once, then the largest upper confidence bound."""
    runs = np.arange(len(estimates))
    never = counts == 0
    index = estimates + np.sqrt(2 * np.log(max(t, 1)) / np.maximum(counts, 1))
    index = index + 1e-9 * rng.random(index.shape)
    a = index.argmax(axis=1)
    has_unpulled = never.any(axis=1)
    a[has_unpulled] = never[runs[has_unpulled]].argmax(axis=1)
    return a


def thompson(estimates, counts, t, rng):
    """One sample from each arm's Beta posterior; pull the largest."""
    wins = estimates * counts
    return rng.beta(1 + wins, 1 + counts - wins).argmax(axis=1)


def wander(means, t, rng):
    return np.clip(means + 0.01 * rng.normal(size=means.shape), 0.0, 1.0)


def worst_arm_rises(means, t, rng):
    if t == 1499:
        means = means.copy()
        means[np.arange(len(means)), means.argmin(axis=1)] = 1.0
    return means


METHODS = {
    "epsilon 0.1, averages": dict(choose=epsilon_greedy(0.1)),
    "epsilon 0.1, step 0.1": dict(choose=epsilon_greedy(0.1), step=0.1),
    "greedy from 2, step 0.1": dict(choose=greedy, initial=2.0, step=0.1),
    "UCB1": dict(choose=ucb1),
    "Thompson": dict(choose=thompson),
}
rng = np.random.default_rng(1)
start = rng.uniform(0.0, 1.0, size=(1000, 10))
print("regret per pull,            fixed     all arms    worst arm jumps")
print("last 500 of 3000 pulls       arms       wander      to 1.0 at 1500")
for name, kw in METHODS.items():
    cells = [play(start, rng=rng, pulls=3000, change=c, **kw)[:, -500:].mean()
             for c in (None, wander, worst_arm_rises)]
    print(f"{name:24s} {cells[0]:8.3f} {cells[1]:12.3f} {cells[2]:15.3f}")
