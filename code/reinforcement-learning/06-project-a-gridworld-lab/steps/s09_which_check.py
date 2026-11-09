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


def td_target_twice(q, method, r, to, b, eps, gamma, terminated):
    """The bug: gamma applied twice. It reads like a harmless repeat of the line above."""
    return r if terminated else r + gamma * gamma * max(q[to])


class PaidOnLeaving(GridWorld):
    """The bug: pays what the cell being left pays, not the one being entered."""

    def step(self, a):
        left = self.s
        to, _, terminated, truncated, info = super().step(a)
        return to, self.rewards.get(left, self.cost), terminated, truncated, info


class WrongSign(GridWorld):
    """The bug: the cost per move has the wrong sign, so each move pays."""

    def step(self, a):
        to, reward, terminated, truncated, info = super().step(a)
        return to, reward if terminated else -reward, terminated, truncated, info


class NoSlipInModel(GridWorld):
    """The bug: the world slips, and the model forgot."""

    def arrays(self):
        slip, self.slip = self.slip, 0.0
        model = super().arrays()
        self.slip = slip
        return model


LEDGE = dict(rows=4, cols=6, rewards={(3, 5): 10.0, **{(3, c): -10.0 for c in range(1, 5)}},
             cost=-1.0, start=(3, 0), limit=200)


def checks(env, gamma, seeds=range(20)):
    """Three checks on one case: the curve, the arrays against samples, and the gap."""
    first, last, gaps = [], [], []
    for seed in seeds:
        q, curve = train(env, "q", seed, gamma)
        first.append(sum(curve[:100]) / 100)
        last.append(sum(curve[-100:]) / 100)
        gaps.append(gap(env, q, gamma))
    env.reset(0)
    return (np.median(last) >= np.median(first), check_arrays(env, 500) < 0.1, np.median(gaps) < 0.01)


LAKE = dict(rows=4, cols=4, rewards={(3, 3): 1.0, (1, 1): -1.0, (1, 3): -1.0, (2, 0): -1.0}, slip=0.2, limit=200)
TWO_PRIZES = {(0, 2): 0.3, (4, 4): 1.0}
COSTLY = dict(rows=5, cols=5, walls=[(1, 1), (2, 1), (3, 1)], rewards=TWO_PRIZES, cost=-0.02, limit=200)
CASES = [("correct", GridWorld, COSTLY, False), ("correct", GridWorld, LEDGE, False),
         ("correct", GridWorld, LAKE, False), ("gamma twice", GridWorld, COSTLY, True),
         ("gamma twice", GridWorld, LEDGE, True), ("paid on leaving", PaidOnLeaving, LEDGE, False),
         ("wrong sign", WrongSign, LEDGE, False), ("no slip in model", NoSlipInModel, LAKE, False),
         ("no slip in model", NoSlipInModel, dict(LEDGE, slip=0.1), False)]
right = td_target
print("case              cells  curve rose  arrays match samples  gap below 0.01")
for label, make, spec, twice in CASES:
    td_target = td_target_twice if twice else right
    rose, match, close = checks(make(**spec), 0.9)
    size = spec["rows"] * spec["cols"]
    marks = ["pass" if ok else "FAIL" for ok in (rose, match, close)]
    print(f"{label:17s} {size:5d}  {marks[0]:10s}  {marks[1]:20s}  {marks[2]}")
