import numpy as np

RUNS, EPISODES, ARMS = 1000, 300, 10
ALPHA, EPSILON = 0.1, 0.1


def act(q, rng):
    """Epsilon-greedy on each run's row, ties broken at random."""
    noise = rng.random(q.shape) * 1e-9
    greedy = (q + noise).argmax(axis=1)
    explore = rng.random(len(q)) < EPSILON
    return np.where(explore, rng.integers(0, q.shape[1], len(q)), greedy)


def q_learning(seed=0):
    """State A: 0 = left to B, 1 = right to the end. State B: ARMS actions, reward N(-0.1, 1), then the end."""
    rng = np.random.default_rng(seed)
    qa, qb = np.zeros((RUNS, 2)), np.zeros((RUNS, ARMS))
    left = np.zeros(EPISODES)
    rows = np.arange(RUNS)
    for episode in range(EPISODES):
        a = act(qa, rng)
        left[episode] = (a == 0).mean()
        to_b = a == 0
        qa[rows, a] += ALPHA * (np.where(to_b, qb.max(axis=1), 0.0) - qa[rows, a])
        b = act(qb, rng)
        r = rng.normal(-0.1, 1.0, RUNS)
        qb[rows[to_b], b[to_b]] += ALPHA * (r[to_b] - qb[rows[to_b], b[to_b]])
    return left, qa


left, qa = q_learning()
print("episode       1     10     25     50    100    300")
print("left taken " + " ".join(f"{left[e - 1]:6.1%}" for e in (1, 10, 25, 50, 100, 300)))
print(f"Q(A, left) after 300 episodes: {qa[:, 0].mean():.3f}; true value -0.1; right is worth 0")
