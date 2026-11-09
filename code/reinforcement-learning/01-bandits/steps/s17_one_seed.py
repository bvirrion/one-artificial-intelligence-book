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


def thompson(estimates, counts, t, rng):
    """One sample from each arm's Beta posterior; pull the largest."""
    wins = estimates * counts
    return rng.beta(1 + wins, 1 + counts - wins).argmax(axis=1)


def final_regret(arms, choose, runs, seed):
    rng = np.random.default_rng(seed)
    means = np.tile(arms, (runs, 1))
    chosen, _ = play(means, choose, 1000, rng)
    return regret(means, chosen)[:, -1].mean()


arms = np.array([0.5] + [0.45] * 9)
wins = 0
for seed in range(200):
    eps = final_regret(arms, epsilon_greedy(0.1), 1, seed)
    th = final_regret(arms, thompson, 1, seed)
    wins += eps < th
    if seed < 5:
        print(f"seed {seed}: epsilon 0.1 {eps:5.1f}, Thompson {th:5.1f}")
print(f"epsilon 0.1 won on {wins} seeds of 200, one run each")
eps = final_regret(arms, epsilon_greedy(0.1), 2000, 1000)
th = final_regret(arms, thompson, 2000, 1000)
print(f"mean of 2000 runs: epsilon 0.1 {eps:.1f}, Thompson {th:.1f}")
