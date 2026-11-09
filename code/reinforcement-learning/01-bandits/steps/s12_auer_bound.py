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


def auer_bound(means, n):
    """Theorem 1 of Auer, Cesa-Bianchi and Fischer: UCB1's expected regret."""
    gaps = means.max() - means
    return 8 * np.log(n) * (1 / gaps[gaps > 0]).sum() + (1 + np.pi**2 / 3) * gaps.sum()


rng = np.random.default_rng(1)
arms = np.linspace(0.05, 0.95, 10)
means = np.tile(arms, (200, 1))
chosen, _ = play(means, ucb1, 100_000, rng)
total = regret(means, chosen)
print("     n   measured      bound   bound / measured")
for n in (100, 1000, 10_000, 100_000):
    got, limit = total[:, n - 1].mean(), auer_bound(arms, n)
    print(f"{n:6d} {got:10.1f} {limit:10.1f} {limit / got:18.1f}")
