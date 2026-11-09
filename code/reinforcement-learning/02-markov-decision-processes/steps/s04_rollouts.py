import numpy as np

UP, RIGHT, DOWN, LEFT = 0, 1, 2, 3
MOVES = [(-1, 0), (0, 1), (1, 0), (0, -1)]
SIZE, START = 5, 20
PRIZES = {10: 5.0, 4: 7.0}  # the near prize and the far prize


class Grid:
    """A 5 by 5 grid. A state is row * 5 + column. A wall leaves you in place."""

    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.s = START
        return self.s

    def step(self, a):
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


env = Grid()
for name, policy in (("to the near prize", to_near()), ("to the far prize", to_far())):
    for gamma in (0.9, 0.99):
        mean, se = rollout_mean(env, policy, gamma)
        print(f"{name}, gamma {gamma}: {mean:.3f} (standard error {se:.3f})")
