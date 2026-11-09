import numpy as np
from lab.rl_envs import GridWorld

GAMMA = 0.95


def grid():
    """5 x 5, five walls, a cost of 1 a step, the goal in the far corner; at most 50 steps."""
    return GridWorld(5, 5, walls=[(1, 1), (1, 3), (3, 1), (3, 2), (2, 3)], rewards={(4, 4): -1.0}, cost=-1.0,
                     limit=50)


def logger(eps):
    """The logging policy: right or down at random; with chance eps, any of the four moves instead."""
    def act(s, rng):
        return int(rng.integers(4)) if rng.random() < eps else int(rng.choice([1, 2]))
    return act


def collect(env, act, episodes, seed):
    """A log of (s, a, r, s', terminated) from whole episodes of act."""
    rng, log, returns = np.random.default_rng(seed), [], []
    for _ in range(episodes):
        s, total, done = env.reset(seed=int(rng.integers(2**31))), 0.0, False
        while not done:
            a = act(s, rng)
            s2, r, terminated, truncated, _ = env.step(a)
            log.append((s, a, r, s2, terminated))
            s, total, done = s2, total + r, terminated or truncated
        returns.append(total)
    return log, returns


env = grid()
log, returns = collect(env, logger(0.0), 200, 0)
counts = np.zeros((env.n_states, 4), int)
for s, a, *_ in log:
    counts[s, a] += 1
free = env.n_states - len(env.walls) - 1  # cells an agent can stand in, the goal excluded
print(f"{len(log):,} transitions from 200 episodes; mean return {np.mean(returns):.1f}, reached the goal in "
      f"{sum(r > -50 for r in returns)}")
print(f"pairs (s, a) seen: {(counts > 0).sum()} of {4 * free}; per move up, right, down, left: {(counts > 0).sum(0)}")
