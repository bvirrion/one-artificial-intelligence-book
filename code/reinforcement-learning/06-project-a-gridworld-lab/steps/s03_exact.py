import numpy as np
from lab.rl_envs import CliffWalk, GridWorld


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


print("grid     V* at start  sweeps  gap of Q*  gap of an all-zero table")
for name, (env, gamma) in grids().items():
    q, sweeps = solve(env, gamma)
    zero = np.zeros_like(q)
    print(f"{name:7s}  {q[env.start].max():11.4f}  {sweeps:6d}", end="  ")
    print(f"{gap(env, q, gamma):9.4f}  {gap(env, zero, gamma):9.4f}")
