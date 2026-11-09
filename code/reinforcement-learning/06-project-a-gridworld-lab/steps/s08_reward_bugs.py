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


def report(env, gamma, label, seeds=range(20)):
    """Median first and last returns over seeds, whether the curve rose, and the median gap."""
    first, last, gaps = [], [], []
    for seed in seeds:
        q, curve = train(env, "q", seed, gamma)
        first.append(sum(curve[:100]) / 100)
        last.append(sum(curve[-100:]) / 100)
        gaps.append(gap(env, q, gamma))
    rose = "yes" if np.median(last) > np.median(first) else "no"
    scores = f"first 100 {np.median(first):7.3f}  last 100 {np.median(last):7.3f}"
    print(f"{label:10s} {scores}  rose {rose:3s}  gap {np.median(gaps):.4f}")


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


def ending(env, q, limit=30):
    """Where the greedy path ends on the true grid, and in how many moves."""
    s, moves = env.start, 0
    while moves < limit and s not in env.rewards:
        s = env.land(s, int(np.argmax(q[s])))[0]
        moves += 1
    return f"{moves} moves, paid {env.rewards.get(s, 0.0)}" if s in env.rewards else f"no end in {limit}"


gamma = 0.9
truth = GridWorld(**LEDGE)
for label, env in (("correct", truth), ("on leaving", PaidOnLeaving(**LEDGE)), ("wrong sign", WrongSign(**LEDGE))):
    report(env, gamma, label)
    print("  greedy path:", ending(truth, train(env, "q", 0, gamma)[0]))
