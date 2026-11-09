import numpy as np
from sklearn.linear_model import LogisticRegression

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


def soft_policy(reward):
    """Soft value iteration: V[t, s] = r(s) + log sum_a exp V[t + 1, next(s, a)], V = 0 at the goal;
    the maximum-entropy policy is exp(Q - V). Chapter 22 derives it."""
    v, policy = np.zeros(SIZE * SIZE), np.zeros((HORIZON, SIZE * SIZE, 4))
    for t in reversed(range(HORIZON)):
        q = reward[:, None] + v[NEXT]
        v = np.logaddexp.reduce(q, axis=1)
        v[-1] = 0.0
        policy[t] = np.exp(q - v[:, None])
        policy[t, -1] = 0.25
    return policy


def maxent_irl(paths, phi, starts, steps=2000, lr=0.2):
    """Gradient ascent on the demonstrations' log-likelihood: the gradient is the expert's feature counts minus
    the model's."""
    w, expert = np.zeros(phi.shape[1]), expert_counts(paths, phi)
    for i in range(steps + 1):
        model = visitation(soft_policy(phi @ w), starts).sum(0) @ phi
        if i % 500 == 0:
            yield i, w.copy(), expert - model
        w += lr * (expert - model)


def local_view(terrain, s):
    """What a cloned driver sees: the terrain of its cell and its four neighbours, and the way to the goal."""
    r, c = divmod(s, SIZE)
    cells = [s, *NEXT[s]]
    return np.concatenate([np.eye(3)[terrain.ravel()[cells]].ravel(), [(SIZE - 1 - r) / SIZE, (SIZE - 1 - c) / SIZE]])


def clone(terrain, paths):
    """Behavioural cloning, as in chapter 14: a softmax regression from the local view to the action taken."""
    x = [local_view(terrain, s) for p in paths for s in p[:-1]]
    y = [next(a for a in range(4) if NEXT[s, a] == s2) for p in paths for s, s2 in zip(p, p[1:], strict=False)]
    model = LogisticRegression(max_iter=2000).fit(x, y)
    return lambda new_terrain, t, s: model.classes_[model.predict_proba([local_view(new_terrain, s)])[0].argmax()]


def planner(reward):
    q = q_values(reward)
    return lambda new_terrain, t, s: q[t, s].argmax()


def evaluate(act, terrain):
    """From every cell but the goal: the share that reaches it, and the mean return under the true reward."""
    true, returns, reached = features(terrain) @ TRUE_W, [], 0
    for s in range(SIZE * SIZE - 1):
        total = 0.0
        for t in range(HORIZON):
            if s == SIZE * SIZE - 1:
                reached += 1
                break
            total += true[s]
            s = NEXT[s, act(terrain, t, s)]
        returns.append(total)
    return reached / (SIZE * SIZE - 1), np.mean(returns)


terrain = make_map(0)
phi = features(terrain)
starts = np.random.default_rng(0).choice(SIZE * SIZE - 1, 20, replace=False)
demos = demonstrate(phi @ TRUE_W, starts)
*_, (_, w, _) = maxent_irl(demos, phi, starts)
cloned = clone(terrain, demos)
for seed in (0, 1, 2):
    new = make_map(seed)
    phi_new = features(new)
    print(f"map {seed}" + (" (the demonstrations' map)" if seed == 0 else ""))
    for name, act in (("optimal", planner(phi_new @ TRUE_W)), ("learned reward", planner(phi_new @ w)),
                      ("cloned policy", cloned)):
        reached, mean = evaluate(act, new)
        print(f"  {name:14s}: reaches the goal from {reached:.0%} of cells, mean true return {mean:.2f}")
