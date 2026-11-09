import random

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


def train(env, method, seed, gamma=0.9, episodes=EPISODES):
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
    return q, curve


METHODS = ("mc", "sarsa", "q", "expected")
# What each method must reach, from the table above. 0.01 means the exact answer.
# The rest are what the run gave, and each has a name: 17 and 19 moves on the cliff, the
# near prize, and Monte Carlo's noise on the lake.
LIMITS = {
    "mc": {"cliff": 5.2, "prizes": 0.21, "lake": 0.24},
    "sarsa": {"cliff": 3.5, "prizes": 0.21, "lake": 0.01},
    "q": {"cliff": 0.01, "prizes": 0.01, "lake": 0.01},
    "expected": {"cliff": 3.5, "prizes": 0.21, "lake": 0.01},
}


def acceptance(learn, seeds):
    """Every method, on every grid: the median gap over the seeds must be within its limit."""
    failures = []
    for name, (env, gamma) in grids().items():
        for method in METHODS:
            gaps = sorted(gap(env, learn(env, method, seed, gamma), gamma) for seed in seeds)
            if gaps[len(gaps) // 2] >= LIMITS[method][name]:
                failures.append(f"{name}/{method}: {gaps[len(gaps) // 2]:.4f}")
    return failures


def learned(env, method, seed, gamma):
    return train(env, method, seed, gamma)[0]


def random_table(env, method, seed, gamma):
    """The mutant: a learner that learns nothing. The test must reject it."""
    return np.random.default_rng(seed).normal(size=(env.n_states, 4)).tolist()


print("the real learners fail on:", acceptance(learned, range(20)))
print("the mutant fails on:")
for line in acceptance(random_table, range(20)):
    print(" ", line)
