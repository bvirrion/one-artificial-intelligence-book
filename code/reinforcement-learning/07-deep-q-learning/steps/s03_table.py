import numpy as np
from lab.rl_control import CartPole, VecCartPole


def score(policy, episodes=20, seed=1000):
    """Mean and worst return of a policy over separate episodes."""
    env, returns = CartPole(), []
    for i in range(episodes):
        s, total, over = env.reset(seed + i), 0.0, False
        while not over:
            s, r, terminated, truncated, _ = env.step(policy(s))
            total += r
            over = terminated or truncated
        returns.append(total)
    return float(np.mean(returns)), float(np.min(returns))


LOW = np.array([-2.4, -3.0, -0.21, -3.0])
HIGH = -LOW


def bin_of(states, bins):
    """Cut each of the four numbers into bins, and number the resulting boxes."""
    cells = np.clip(((states - LOW) / (HIGH - LOW) * bins).astype(int), 0, bins - 1)
    return cells @ bins ** np.arange(4)


def learn(bins, steps=15000, runs=100, alpha=0.2, gamma=0.99):
    """Q-learning on the boxes, with 100 carts and 100 tables in parallel."""
    rng = np.random.default_rng(bins)
    env = VecCartPole(runs, seed=bins)
    q = np.zeros((runs, bins**4, 2), np.float32)
    row = np.arange(runs)
    s = env.reset()
    for t in range(steps):
        eps = max(0.05, 1 - t / 10000)
        cell = bin_of(s, bins)
        a = np.where(rng.random(runs) < eps, rng.integers(0, 2, runs), q[row, cell].argmax(axis=1))
        s2, r, terminated, truncated, info = env.step(a)
        after = bin_of(info["final_obs"], bins)
        target = r + gamma * q[row, after].max(axis=1) * ~terminated
        q[row, cell, a] += alpha * (target - q[row, cell, a])
        s = s2
    return q


print("bins  boxes       boxes seen, median  return, median of 100 tables")
for bins in (3, 6, 10, 15):
    q = learn(bins)
    seen = (q != 0).any(axis=2).sum(axis=1)
    finals = [score(lambda s, i=i, q=q, bins=bins: int(q[i, bin_of(s, bins)].argmax()), episodes=5)[0]
              for i in range(100)]
    print(f"{bins:4d}  {bins**4:9d}  {np.median(seen):18.0f}  {np.median(finals):10.1f}")
