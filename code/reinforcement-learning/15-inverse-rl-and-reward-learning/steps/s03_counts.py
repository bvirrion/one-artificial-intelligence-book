import numpy as np

SIZE, HORIZON = 8, 30
TERRAIN = ("road", "grass", "water")
TRUE_W = np.array([-0.1, -0.3, -1.0])  # the hidden reward: a cost per step on each terrain
MOVES = ((-1, 0), (1, 0), (0, -1), (0, 1))  # up, down, left, right


def make_map(seed):
    """A random 8 x 8 map of terrains; the goal, bottom right, is road. Returns the terrain index of each cell."""
    terrain = np.random.default_rng(seed).choice(3, size=(SIZE, SIZE), p=[0.35, 0.45, 0.2])
    terrain[-1, -1] = 0
    return terrain


def features(terrain):
    """phi(s): one-hot terrain of each cell, shape (cells, 3). The goal is absorbing and has none."""
    phi = np.eye(3)[terrain.ravel()]
    phi[-1] = 0.0
    return phi


def step_table():
    """next[s, a]: the cell a move leads to; a wall leaves the walker where it is, and the goal keeps it."""
    nxt = np.zeros((SIZE * SIZE, 4), dtype=int)
    for s in range(SIZE * SIZE):
        r, c = divmod(s, SIZE)
        for a, (dr, dc) in enumerate(MOVES):
            nxt[s, a] = min(max(r + dr, 0), SIZE - 1) * SIZE + min(max(c + dc, 0), SIZE - 1)
    nxt[-1] = SIZE * SIZE - 1
    return nxt


NEXT = step_table()


def q_values(reward):
    """Exact finite-horizon value iteration: Q[t, s, a] = r(s) + V[t + 1, next(s, a)], with V = 0 at the goal."""
    v = np.zeros(SIZE * SIZE)
    q = np.zeros((HORIZON, SIZE * SIZE, 4))
    for t in reversed(range(HORIZON)):
        q[t] = reward[:, None] + v[NEXT]
        q[t, -1] = 0.0
        v = q[t].max(1)
    return q


def demonstrate(reward, starts):
    """The optimal path from each start: the first best action at every step, until the goal or the horizon."""
    q, paths = q_values(reward), []
    for s in starts:
        path = [s]
        for t in range(HORIZON - 1):
            if s == SIZE * SIZE - 1:
                break
            s = NEXT[s, q[t, s].argmax()]
            path.append(s)
        paths.append(path)
    return paths


def explains(reward, paths):
    """True if every step of every path takes an action that is optimal under reward, as the exact solver says."""
    q = q_values(reward)
    for path in paths:
        for t, (s, s_next) in enumerate(zip(path, path[1:], strict=False)):
            taken = [a for a in range(4) if NEXT[s, a] == s_next]
            if q[t, s, taken].max() < q[t, s].max() - 1e-9:
                return False
    return True


def expert_counts(paths, phi):
    """Feature expectations of the demonstrations: the mean, over paths, of the summed features of their states."""
    return np.mean([phi[path].sum(0) for path in paths], 0)


def visitation(policy, starts):
    """D[t, s]: the probability of being in s at step t, from the starts' empirical distribution, under
    policy[t, s, a]; the mass that reaches the goal stays there."""
    d = np.zeros((HORIZON, SIZE * SIZE))
    d[0] = np.bincount(starts, minlength=SIZE * SIZE) / len(starts)
    for t in range(HORIZON - 1):
        np.add.at(d[t + 1], NEXT, d[t][:, None] * policy[t])
    return d


terrain = make_map(0)
phi = features(terrain)
starts = np.random.default_rng(0).choice(SIZE * SIZE - 1, 20, replace=False)
demos = demonstrate(phi @ TRUE_W, starts)
expert = expert_counts(demos, phi)
uniform = np.full((HORIZON, SIZE * SIZE, 4), 0.25)
random_walk = visitation(uniform, starts).sum(0) @ phi
print("feature expectations (road, grass, water) per demonstration:")
print(f"  expert       {np.round(expert, 2)}, return {expert @ TRUE_W:.3f}")
print(f"  random walk  {np.round(random_walk, 2)}, return {random_walk @ TRUE_W:.3f}")
for name, w in (("true", TRUE_W), ("zero", np.zeros(3))):
    print(f"  under the {name} reward, the expert's return minus the walk's: {(expert - random_walk) @ w:.3f}")
