import random
import time

import numpy as np
from lab.rl_envs import CliffWalk, GridWorld

EPISODES = 1000


def grids():
    """Three grids and their discounts: a costly edge, two prizes, and a slippery floor."""
    cliff = CliffWalk(limit=200)
    prizes = GridWorld(5, 5, walls=[(1, 1), (2, 1), (3, 1)], rewards={(0, 2): 0.3, (4, 4): 1.0}, limit=200)
    holes = {(1, 1): -1.0, (1, 3): -1.0, (2, 0): -1.0}
    lake = GridWorld(4, 4, rewards={(3, 3): 1.0, **holes}, slip=0.2, limit=200)
    return {"cliff": (cliff, 0.99), "prizes": (prizes, 0.9), "lake": (lake, 0.9)}


def check_arrays(env, samples=2000):
    """Does the model agree with the world? Sample each pair and compare."""
    P, r, terminal = env.arrays()
    worst = 0.0
    for s in np.flatnonzero(~terminal):
        if s in env.walls or s in env.traps:
            continue
        for a in range(4):
            seen, paid = np.zeros(env.n_states), 0.0
            for _ in range(samples):
                env.s = int(s)
                to, reward, _, _, _ = env.step(a)
                seen[to] += 1
                paid += reward
            worst = max(worst, np.abs(seen / samples - P[s, a]).max(), abs(paid / samples - r[s, a]))
    return worst


def solve(env, gamma):
    """Q* by value iteration on the arrays, and how many sweeps it took."""
    P, r, terminal = env.arrays()
    q, sweeps = np.zeros_like(r), 0
    while True:
        new = r + gamma * P @ (q.max(axis=1) * ~terminal)
        new[terminal] = 0.0
        sweeps += 1
        if np.abs(new - q).max() < 1e-10:
            return new, sweeps
        q = new


def policy_value(env, q, gamma):
    """V of the greedy policy of a table, by a linear solve: no sampling, so no noise."""
    P, r, terminal = env.arrays()
    s, pi = np.arange(env.n_states), np.asarray(q).argmax(axis=1)
    return np.linalg.solve(np.eye(env.n_states) - gamma * P[s, pi] * ~terminal[:, None], r[s, pi] * ~terminal)


def gap(env, q, gamma):
    return max(0.0, float(solve(env, gamma)[0][env.start].max() - policy_value(env, q, gamma)[env.start]))


def td_target(q, method, r, to, b, eps, gamma, terminated):
    if terminated:
        return r
    if method == "sarsa":
        return r + gamma * q[to][b]
    if method == "q":
        return r + gamma * max(q[to])
    return r + gamma * (eps * sum(q[to]) / 4 + (1 - eps) * max(q[to]))  # expected SARSA, ties ignored


def act(q, s, eps, rng):
    if rng.random() < eps:
        return rng.randrange(4)
    best = max(q[s])
    return rng.choice([a for a in range(4) if q[s][a] == best])


def train(env, method, seed, gamma=0.9, episodes=EPISODES, watch=None):
    """One method, one seed. Exploring falls to 0 halfway through, the step from 0.5 to 0.05."""
    rng = random.Random(seed)
    q = [[0.0] * 4 for _ in range(env.n_states)]
    env.reset(seed)
    curve = []
    for episode in range(episodes):
        eps = max(0.0, 1 - 2 * episode / episodes)
        alpha = 0.5 - 0.45 * episode / episodes
        s, total, history, over = env.reset(), 0.0, [], False
        a = act(q, s, eps, rng)
        while not over:
            to, r, terminated, truncated, _ = env.step(a)
            b = act(q, to, eps, rng)
            total += r
            if method == "mc":
                history.append((s, a, r))
            else:
                q[s][a] += alpha * (td_target(q, method, r, to, b, eps, gamma, terminated) - q[s][a])
            s, a, over = to, b, terminated or truncated
        if method == "mc":
            g = 0.0 if terminated else max(q[s])  # a truncated episode bootstraps
            for state, action, reward in reversed(history):
                g = reward + gamma * g
                q[state][action] += alpha * (g - q[state][action])
        curve.append(total)
        if watch is not None:
            watch(q, env.t)
    return q, curve


class Ruler:
    """The gap, cheaply: the model is read once, and only the greedy policy is solved each time."""

    def __init__(self, env, gamma):
        self.P, self.r, self.terminal = env.arrays()
        self.gamma, self.start, self.best = gamma, env.start, solve(env, gamma)[0][env.start].max()

    def __call__(self, q):
        s, pi = np.arange(self.r.shape[0]), np.asarray(q).argmax(axis=1)
        keep = ~self.terminal
        v = np.linalg.solve(np.eye(s.size) - self.gamma * self.P[s, pi] * keep[:, None], self.r[s, pi] * keep)
        return max(0.0, float(self.best - v[self.start]))


def track(env, method, seed, gamma, ruler, every=10):
    """Moves used so far and the gap, every so many episodes."""
    moves, count, rows = [0], [0], []

    def watch(q, episode_moves):
        moves[0] += episode_moves
        count[0] += 1
        if count[0] % every == 0:
            rows.append((moves[0], ruler(q)))

    train(env, method, seed, gamma, watch=watch)
    return rows


print("grid     sweeps  method     moves to gap < 0.01  seconds per run (median of 20)")
for name, (env, gamma) in grids().items():
    ruler, sweeps = Ruler(env, gamma), solve(env, gamma)[1]
    for method in ("mc", "sarsa", "q", "expected"):
        first, began = [], time.perf_counter()
        for seed in range(20):
            rows = track(env, method, seed, gamma, ruler)
            first.append(next((m for m, g in rows if g < 0.01), None))
        seconds = (time.perf_counter() - began) / 20
        reached = sorted(m for m in first if m is not None)
        middle = reached[len(reached) // 2] if len(reached) > 10 else "never"
        print(f"{name:7s}  {sweeps:6d}  {method:9s}  {middle!s:>10s}  reached by {len(reached):2d}/20  {seconds:6.2f}")
