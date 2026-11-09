import numpy as np
from lab.rl_envs import GridWorld

GAMMA, UP, RIGHT, DOWN, LEFT = 0.95, 0, 1, 2, 3


def maze(start):
    """7 x 7, a cost of 1 a step, the goal in the bottom right corner; at most 30 steps."""
    return GridWorld(7, 7, rewards={(6, 6): 0.0}, cost=-1.0, start=start, limit=30)


def to_corner(s, seen):
    """Logger A: down to row 3, right to the centre, then down and left to the empty bottom left corner."""
    row, col = divmod(s, 7)
    if not seen:
        return DOWN if row < 3 else RIGHT
    return DOWN if row < 6 else LEFT


def to_goal(s, seen):
    """Logger B, which starts at the centre: right to the wall, then down to the goal."""
    return RIGHT if s % 7 < 6 else DOWN


def collect(start, act, episodes, rng, noise=0.1):
    env, log = maze(start), []
    for _ in range(episodes):
        s, done, seen = env.reset(), False, False
        while not done:
            a = int(rng.integers(4)) if rng.random() < noise else act(s, seen)
            s2, r, terminated, truncated, _ = env.step(a)
            log.append((s, a, r, s2, terminated))
            s, done, seen = s2, terminated or truncated, seen or s2 == 24
    return log


def tables(log):
    s, a, r, s2, done = (np.array(x) for x in zip(*log, strict=True))
    counts = np.zeros((49, 4))
    np.add.at(counts, (s, a), 1)
    return s, a, r, s2, done, counts


def fitted_q(log, alpha=0.0, iterations=200, inner=100):
    """Fitted Q-iteration on the table, untried pairs left at their initial 0. With alpha > 0, CQL's tabular update
    as in the offline RL chapter: gradient steps on alpha (logsumexp Q - E_beta Q) + E_beta (Q - target)^2 / 2."""
    s, a, r, s2, done, counts = tables(log)
    beta, live = counts / np.maximum(counts.sum(1, keepdims=True), 1), counts.sum(1, keepdims=True) > 0
    q = np.zeros((49, 4))
    for _ in range(iterations):
        total = np.zeros_like(q)
        np.add.at(total, (s, a), r + GAMMA * q.max(1)[s2] * ~done)
        target = total / np.maximum(counts, 1)
        if alpha == 0:
            q = np.where(counts > 0, target, q)
            continue
        for _ in range(inner):
            mu = np.exp(q - q.max(1, keepdims=True))
            mu /= mu.sum(1, keepdims=True)
            q -= 0.5 / max(1.0, alpha) * (alpha * (mu - beta) + beta * (q - target)) * live
    return q


def play(table):
    """Steps to the goal from the top left corner by the greedy policy, or 30 if it never arrives."""
    env = maze((0, 0))
    s, steps, done = env.reset(), 0, False
    while not done:
        s, _, terminated, truncated, _ = env.step(int(table[s].argmax()))
        steps, done = steps + 1, terminated or truncated
    return steps if terminated else 30


rng = np.random.default_rng(0)
corner, goal = collect((0, 0), to_corner, 60, rng), collect((3, 3), to_goal, 20, rng)
log, counts = corner + goal, tables(corner + goal)[5]
print(f"log: {len(log)} transitions; episodes reaching the goal: {sum(x[4] for x in corner)} of 60 from the top left, "
      f"{sum(x[4] for x in goal)} of 20 from the centre; centre counts up {counts[24, 0]:.0f}, right "
      f"{counts[24, 1]:.0f}, down {counts[24, 2]:.0f}, left {counts[24, 3]:.0f}")
clone = counts + 1e-9 * rng.random(counts.shape)
naive, cql = fitted_q(log), fitted_q(log, alpha=1.0)
tried = counts > 0
print(f"naive fitted Q: {play(naive)} steps; mean Q at tried pairs {naive[tried].mean():.2f}, at untried pairs "
      f"{naive[~tried].mean():.2f}")
print(f"behavioural cloning: {play(clone)} steps; CQL alpha 1: {play(cql)} steps (shortest path 12)")
