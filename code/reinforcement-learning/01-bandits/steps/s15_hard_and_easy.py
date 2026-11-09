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


METHODS = {
    "greedy from 0": dict(choose=greedy),
    "greedy, 1 pull each": dict(choose=greedy, initial=2.0),
    "epsilon 0.1": dict(choose=epsilon_greedy(0.1)),
    "UCB1": dict(choose=ucb1),
    "Thompson": dict(choose=thompson),
}


def compare(arms, runs=2000, pulls=1000, seed=1):
    rng = np.random.default_rng(seed)
    means = np.tile(arms, (runs, 1))
    print("  method               regret  (std. error)  best arm, last 100")
    for name, kw in METHODS.items():
        chosen, _ = play(means, kw["choose"], pulls, rng, kw.get("initial", 0.0))
        end = regret(means, chosen)[:, -1]
        share = (chosen[:, -100:] == arms.argmax()).mean()
        print(f"  {name:19s} {end.mean():7.1f} {end.std() / runs**0.5:12.2f} {share:17.2f}")


print("easy: one arm at 0.9, nine at 0.1")
compare(np.array([0.9] + [0.1] * 9))
print("hard: one arm at 0.5, nine at 0.45")
compare(np.array([0.5] + [0.45] * 9))
