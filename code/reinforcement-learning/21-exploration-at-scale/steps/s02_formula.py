import numpy as np


def deep_sea(N, choose, learn=None, seeds=100, cap=30_000, seed=0):
    """DeepSea of size N for many seeds at once: N rows, the agent starts at column 0 and descends one row a step,
    moving right (action 1) or left (action 0, not below column 0). Right costs 0.01 / N; arriving at column N, by
    going right at every step, pays 1. choose(row, col, rng) gives the actions, learn(trajectory) updates the agent.
    Returns, for each seed, the episode of the first reward (cap if none)."""
    rng, first = np.random.default_rng(seed), np.full(seeds, cap)
    for episode in range(1, cap + 1):
        col, trajectory = np.zeros(seeds, int), []
        for row in range(N):
            a = choose(row, col, rng)
            col2 = np.maximum(col + 2 * a - 1, 0)
            r = -0.01 / N * a + (row == N - 1) * (col2 == N)
            trajectory.append((row, col, a, r, col2))
            col = col2
        first = np.where((col == N) & (first == cap), episode, first)
        if (first < cap).all():
            break
        if learn:
            learn(trajectory)
    return first


def random_agent(N, seeds=100):
    return lambda row, col, rng: rng.integers(2, size=seeds), None


def q_agent(N, eps=0.1, seeds=100, step=0.1):
    """Q-learning, epsilon-greedy, ties broken at random; one backward pass over each episode."""
    q, s = np.zeros((seeds, N, N + 1, 2)), np.arange(seeds)

    def choose(row, col, rng):
        greedy = (q[s, row, col] + 1e-9 * rng.random((seeds, 2))).argmax(1)
        return np.where(rng.random(seeds) < eps, rng.integers(2, size=seeds), greedy)

    def learn(trajectory):
        for row, col, a, r, col2 in reversed(trajectory):
            after = 0.0 if row == N - 1 else q[s, row + 1, col2].max(1)
            q[s, row, col, a] += step * (r + after - q[s, row, col, a])
    return choose, learn



UNIVERSE = 13.77e9 * 365.25 * 24 * 3600  # seconds; WMAP's age of the universe, 13.77 billion years


def expected_episodes(N, eps=None):
    """Mean episodes to the first reward: 2^N for random play; (2 / eps)^N once epsilon-greedy prefers left in every
    row, since each row then goes right only when the coin says explore and the explore move says right."""
    return 2.0**N if eps is None else (2 / eps) ** N


q3, q4 = (deep_sea(N, *q_agent(N)).mean() for N in (3, 4))
print(f"epsilon-greedy, measured growth from N 3 to N 4: x{q4 / q3:.1f}; the formula's x{2 / 0.1:.0f} a row")
for N in (10, 30, 100):
    for name, eps in (("random play", None), ("epsilon-greedy", 0.1)):
        seconds = expected_episodes(N, eps) / 1e6
        print(f"N {N:3d}, {name:14s}: {expected_episodes(N, eps):9.3g} episodes; at a million episodes a second "
              f"{seconds:9.3g} s, {seconds / UNIVERSE:9.3g} times the age of the universe")
