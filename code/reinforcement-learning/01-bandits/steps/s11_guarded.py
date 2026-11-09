import numpy as np


def pull(means, arms, rng):
    """One win or loss for each run."""
    rows = np.arange(len(means))
    return (rng.random(len(means)) < means[rows, arms]).astype(float)


def greedy(estimates, counts, t, rng):
    """The best-looking arm of each run, with ties broken at random."""
    return (estimates + 1e-9 * rng.random(estimates.shape)).argmax(axis=1)


def play(means, choose, pulls, rng, initial=0.0, step=None, base=0.0):
    """Every run pulls `pulls` times. Returns arrays of shape (runs, pulls)."""
    runs, arms = means.shape
    rows = np.arange(runs)
    estimates = np.full((runs, arms), float(initial))
    counts = np.zeros((runs, arms))
    chosen = np.zeros((runs, pulls), dtype=int)
    rewards = np.zeros((runs, pulls))
    for t in range(pulls):
        a = choose(estimates, counts, t, rng)
        r = base + pull(means, a, rng)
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
    """The index, with the division guarded, and no forced first pull."""
    index = estimates + np.sqrt(2 * np.log(max(t, 1)) / np.maximum(counts, 1))
    return (index + 1e-9 * rng.random(index.shape)).argmax(axis=1)


def forced(estimates, counts, t, rng):
    """Pull each arm once, then the largest upper confidence bound."""
    runs = np.arange(len(estimates))
    never = counts == 0
    index = estimates + np.sqrt(2 * np.log(max(t, 1)) / np.maximum(counts, 1))
    index = index + 1e-9 * rng.random(index.shape)
    a = index.argmax(axis=1)
    has_unpulled = never.any(axis=1)
    a[has_unpulled] = never[runs[has_unpulled]].argmax(axis=1)
    return a


rng = np.random.default_rng(1)
means = np.tile(np.linspace(0.05, 0.95, 10), (2000, 1))
print("base pay   guarded: regret, arms tried   forced first pull: regret, arms tried")
for base in (0.0, 1.0, 2.0, 4.0):
    cells = []
    for choose in (ucb1, forced):
        chosen, _ = play(means, choose, 1000, rng, base=base)
        tried = np.mean([len(set(run)) for run in chosen])
        cells += [regret(means, chosen)[:, -1].mean(), tried]
    print(f"{base:8.0f} {cells[0]:17.1f} {cells[1]:11.1f} {cells[2]:27.1f} {cells[3]:11.1f}")
