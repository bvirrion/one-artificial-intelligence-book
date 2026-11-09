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



def count_agent(N, beta=0.1, seeds=100, optimism=None):
    """Q-learning with a count bonus: each visit to (s, a) pays beta / sqrt(n(s, a)) on top of the reward, and Q is
    the mean of its targets. An untried pair is credited with the largest bonus it could still collect, beta per
    remaining row. optimism: start every Q at that value instead, with no bonus."""
    rows, s = np.arange(N), np.arange(seeds)
    start = beta * (N - rows) if optimism is None else np.full(N, optimism)
    q, n = np.zeros((seeds, N, N + 1, 2)) + start[None, :, None, None], np.zeros((seeds, N, N + 1, 2))

    def choose(row, col, rng):
        return (q[s, row, col] + 1e-9 * rng.random((seeds, 2))).argmax(1)

    def learn(trajectory):
        for row, col, a, r, col2 in reversed(trajectory):
            n[s, row, col, a] += 1
            bonus = beta / np.sqrt(n[s, row, col, a]) if optimism is None else 0.0
            after = 0.0 if row == N - 1 else q[s, row + 1, col2].max(1)
            q[s, row, col, a] += (r + bonus + after - q[s, row, col, a]) / n[s, row, col, a]
    return choose, learn



def rewarded(N, choose, learn, episodes, seeds=100, seed=0):
    """The same loop for a fixed number of episodes: whether each seed's episode paid the reward."""
    rng, paid = np.random.default_rng(seed), np.zeros((episodes, seeds), bool)
    for e in range(episodes):
        col, trajectory = np.zeros(seeds, int), []
        for row in range(N):
            a = choose(row, col, rng)
            col2 = np.maximum(col + 2 * a - 1, 0)
            trajectory.append((row, col, a, -0.01 / N * a + (row == N - 1) * (col2 == N), col2))
            col = col2
        paid[e] = col == N
        learn(trajectory)
    return paid


N = 20
for name, kwargs in (("bonus beta 0.001", {"beta": 0.001}), ("bonus beta 0.01", {"beta": 0.01}),
                     ("bonus beta 0.1", {"beta": 0.1}), ("bonus beta 1", {"beta": 1.0}),
                     ("bonus beta 10", {"beta": 10.0}), ("optimism, Q starts at 1", {"optimism": 1.0}),
                     ("optimism, Q starts at 10", {"optimism": 10.0})):
    paid = rewarded(N, *count_agent(N, **kwargs), 3000)
    found = paid.any(0)
    print(f"{name:24s}: {found.sum():3d} of 100 seeds paid by episode 3,000; episodes 2,801-3,000 paid "
          f"{paid[-200:].mean():5.1%}")
