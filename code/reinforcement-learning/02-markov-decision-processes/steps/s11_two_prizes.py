import numpy as np

UP, RIGHT, DOWN, LEFT = 0, 1, 2, 3
MOVES = [(-1, 0), (0, 1), (1, 0), (0, -1)]
SIZE, START = 5, 20
PRIZES = {10: 5.0, 4: 7.0}  # the near prize and the far prize


class Grid:
    """A 5 by 5 grid. A state is row * 5 + column. A wall leaves you in place."""

    def __init__(self, slip=0.0):
        self.slip = slip

    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.s = START
        return self.s

    def step(self, a):
        if self.rng.random() < self.slip:
            a = int(self.rng.integers(4))  # a slip: a random action instead
        row, col = divmod(self.s, SIZE)
        row = min(max(row + MOVES[a][0], 0), SIZE - 1)
        col = min(max(col + MOVES[a][1], 0), SIZE - 1)
        self.s = row * SIZE + col
        reward = PRIZES.get(self.s, 0.0)
        return self.s, reward, self.s in PRIZES, False, {}


def show():
    """The grid: S the start, n the near prize, F the far prize."""
    marks = {START: "S", 10: "n", 4: "F"}
    for row in range(SIZE):
        print(" ".join(marks.get(row * SIZE + col, ".") for col in range(SIZE)))


def episode(env, policy, seed=None):
    """Run to the end. Returns the trajectory as a list of (s, a, r)."""
    trajectory, s, done = [], env.reset(seed), False
    while not done:
        a = policy(s)
        next_s, r, terminated, truncated, _ = env.step(a)
        trajectory.append((s, a, r))
        s, done = next_s, terminated or truncated
    return trajectory


def discounted_return(rewards, gamma):
    """G_t = r_t + gamma * G_{t+1}, from the last reward back to the first."""
    g = 0.0
    for r in reversed(rewards):
        g = r + gamma * g
    return g


def to_near():
    """Up the first column, and left along any other row."""
    policy = np.full(SIZE * SIZE, LEFT)
    policy[[row * SIZE for row in range(3, SIZE)]] = UP
    policy[[row * SIZE for row in range(2)]] = DOWN
    return policy


def to_far():
    """Right along any row, and up the last column."""
    policy = np.full(SIZE * SIZE, RIGHT)
    policy[[row * SIZE + SIZE - 1 for row in range(SIZE)]] = UP
    return policy


def rollout_mean(env, policy, gamma, episodes=10_000, seed=1):
    """The average return from the start, and its standard error."""
    env.reset(seed)
    returns = np.array([
        discounted_return([r for _, _, r in episode(env, lambda s: policy[s])], gamma)
        for _ in range(episodes)
    ])
    return returns.mean(), returns.std() / episodes**0.5


def arrays(slip=0.0):
    """The model: P[s, a, s'] and r[s, a]. A prize state has no outgoing arrows."""
    n = SIZE * SIZE
    P, r = np.zeros((n, 4, n)), np.zeros((n, 4))
    for s in range(n):
        if s in PRIZES:
            continue
        row, col = divmod(s, SIZE)
        for a in range(4):
            for b in range(4):
                to_row = min(max(row + MOVES[b][0], 0), SIZE - 1)
                to_col = min(max(col + MOVES[b][1], 0), SIZE - 1)
                to = to_row * SIZE + to_col
                chance = slip / 4 + (1 - slip) * (a == b)
                P[s, a, to] += chance
                r[s, a] += chance * PRIZES.get(to, 0.0)
    return P, r


def check_arrays(P, r, slip, samples=2000):
    """Compare P and r with the step function, for every state and action."""
    env, worst = Grid(slip), 0.0
    env.reset(2)
    for s in range(SIZE * SIZE):
        if s in PRIZES:
            continue
        for a in range(4):
            seen = np.zeros(SIZE * SIZE)
            for _ in range(samples):
                env.s = s
                seen[env.step(a)[0]] += 1
            se = np.sqrt(P[s, a] * (1 - P[s, a]) / samples) + 1e-9
            worst = max(worst, ((seen / samples - P[s, a]) / se)[P[s, a] > 0].max())
    return worst


def evaluate(P, r, policy, gamma):
    """Solve V = r_pi + gamma P_pi V, for a deterministic policy."""
    states = np.arange(len(policy))
    P_pi, r_pi = P[states, policy], r[states, policy]
    return np.linalg.solve(np.eye(len(policy)) - gamma * P_pi, r_pi)


def q_from_v(P, r, v, gamma):
    """Q(s, a) = r(s, a) + gamma * sum over s' of P(s' | s, a) V(s')."""
    return r + gamma * P @ v


def values_at(slip, gamma):
    P, r = arrays(slip)
    return [evaluate(P, r, policy, gamma)[START] for policy in (to_near(), to_far())]


def crossing(slip, low=0.5, high=0.9999):
    """The discount at which the two prizes are worth the same, by bisection."""
    for _ in range(50):
        mid = (low + high) / 2
        near, far = values_at(slip, mid)
        low, high = (mid, high) if near > far else (low, mid)
    return mid


print("gamma     near     far    (no slip)")
for gamma in (0.5, 0.9, 0.94, 0.95, 0.99, 0.999):
    near, far = values_at(0.0, gamma)
    print(f"{gamma:5.3f} {near:8.3f} {far:7.3f}  {'near' if near > far else 'far'}")
print(f"crossing, no slip: {crossing(0.0):.4f}; formula (5/7)^(1/6) = {(5 / 7) ** (1 / 6):.4f}")
print(f"crossing, slip 0.1: {crossing(0.1):.4f}")
