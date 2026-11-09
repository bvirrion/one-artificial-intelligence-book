import numpy as np

UP, RIGHT, DOWN, LEFT = 0, 1, 2, 3
MOVES = [(-1, 0), (0, 1), (1, 0), (0, -1)]
SIZE, START = 5, 20
PRIZES = {10: 5.0, 4: 7.0}  # the near prize and the far prize


class Grid:
    """A 5 by 5 grid. A state is row * 5 + column. A wall leaves you in place."""

    def __init__(self, slip=0.0, limit=None):
        self.slip, self.limit = slip, limit

    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.s, self.t = START, 0
        return self.s

    def step(self, a):
        if self.rng.random() < self.slip:
            a = int(self.rng.integers(4))  # a slip: a random action instead
        row, col = divmod(self.s, SIZE)
        row = min(max(row + MOVES[a][0], 0), SIZE - 1)
        col = min(max(col + MOVES[a][1], 0), SIZE - 1)
        self.s = row * SIZE + col
        self.t += 1
        reward, terminated = PRIZES.get(self.s, 0.0), self.s in PRIZES
        truncated = not terminated and self.t == self.limit
        return self.s, reward, terminated, truncated, {}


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


def truncated_mean(limit, policy, v, gamma, episodes=10_000):
    """Mean return from the start: counting an ending as final, and bootstrapping."""
    env = Grid(slip=0.1, limit=limit)
    env.reset(3)
    as_final, bootstrapped = [], []
    for _ in range(episodes):
        trajectory = episode(env, lambda s: policy[s])
        g = discounted_return([x[2] for x in trajectory], gamma)
        as_final.append(g)
        # env.s is the state after the last step; a prize state has value 0.
        bootstrapped.append(g + gamma ** len(trajectory) * v[env.s])
    return np.mean(as_final), np.mean(bootstrapped)


P, r = arrays(slip=0.1)
gamma = 0.99
print("limit   far: as final  bootstrapped  true    near: as final  bootstrapped  true")
v_far, v_near = evaluate(P, r, to_far(), gamma), evaluate(P, r, to_near(), gamma)
for limit in (4, 8, 12, 20, 40):
    cells = truncated_mean(limit, to_far(), v_far, gamma) + (v_far[START],)
    cells += truncated_mean(limit, to_near(), v_near, gamma) + (v_near[START],)
    print(f"{limit:5d} {cells[0]:14.3f} {cells[1]:13.3f} {cells[2]:5.3f} "
          f"{cells[3]:15.3f} {cells[4]:13.3f} {cells[5]:5.3f}")
