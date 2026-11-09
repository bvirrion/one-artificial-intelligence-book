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


def distance(env, goal):
    return lambda s: abs(s // env.cols - goal // env.cols) + abs(s % env.cols - goal % env.cols)


class Shaped:
    """A grid with a bonus F(s, s') added to every reward, in the world and in the model."""

    def __init__(self, env, bonus):
        self.env, self.bonus, self.n_states, self.start = env, bonus, env.n_states, env.start

    def arrays(self):
        P, r, terminal = self.env.arrays()
        F = np.array([[self.bonus(s, to) for to in range(self.n_states)] for s in range(self.n_states)])
        extra = (P * F[:, None, :]).sum(axis=2)
        extra[terminal] = 0.0
        return P, r + extra, terminal


def closer_bonus(env, goal, c=0.5):
    d = distance(env, goal)
    return lambda s, to: c if d(to) < d(s) else 0.0


def potential_bonus(env, goal, gamma, c=0.5, end_value=0.0):
    d = distance(env, goal)
    ends = set(env.rewards)

    def phi(s):
        return end_value if s in ends else -c * d(s)

    return lambda s, to: gamma * phi(to) - phi(s), phi


def path_on(env, q, limit=12):
    s, seen = env.start, [env.start]
    while len(seen) <= limit and s not in env.rewards:
        s = env.land(s, int(np.argmax(q[s])))[0]
        seen.append(s)
    return seen


GOALS = {"cliff": 47, "prizes": 24, "lake": 15}
print("grid     gap: none  closer  potential  potential, end -5  largest |Q' + phi - Q|")
for name, (env, gamma) in grids().items():
    goal = GOALS[name]
    q = solve(env, gamma)[0]
    closer = solve(Shaped(env, closer_bonus(env, goal)), gamma)[0]
    bonus, phi = potential_bonus(env, goal, gamma)
    potential = solve(Shaped(env, bonus), gamma)[0]
    wrong = solve(Shaped(env, potential_bonus(env, goal, gamma, end_value=-5.0)[0]), gamma)[0]
    live = ~env.arrays()[2]
    shift = max(abs(potential[s, a] + phi(s) - q[s, a]) for s in np.flatnonzero(live) for a in range(4))
    print(f"{name:7s} {gap(env, q, gamma):10.4f}  {gap(env, closer, gamma):6.4f}  {gap(env, potential, gamma):9.4f}"
          f"  {gap(env, wrong, gamma):17.4f}  {shift:.2e}")
env, gamma = grids()["prizes"]
print("prizes, closer bonus, the greedy path:", path_on(env, solve(Shaped(env, closer_bonus(env, 24)), gamma)[0]))
