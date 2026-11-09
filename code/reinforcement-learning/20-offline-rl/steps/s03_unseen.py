import numpy as np
from lab.rl_envs import GridWorld

GAMMA = 0.95


def grid():
    """5 x 5, five walls, a cost of 1 a step, the goal in the far corner; at most 50 steps."""
    return GridWorld(5, 5, walls=[(1, 1), (1, 3), (3, 1), (3, 2), (2, 3)], rewards={(4, 4): -1.0}, cost=-1.0,
                     limit=50)


def logger(eps):
    """The logging policy: right or down at random; with chance eps, any of the four moves instead."""
    def act(s, rng):
        return int(rng.integers(4)) if rng.random() < eps else int(rng.choice([1, 2]))
    return act


def collect(env, act, episodes, seed):
    """A log of (s, a, r, s', terminated) from whole episodes of act."""
    rng, log, returns = np.random.default_rng(seed), [], []
    for _ in range(episodes):
        s, total, done = env.reset(seed=int(rng.integers(2**31))), 0.0, False
        while not done:
            a = act(s, rng)
            s2, r, terminated, truncated, _ = env.step(a)
            log.append((s, a, r, s2, terminated))
            s, total, done = s2, total + r, terminated or truncated
        returns.append(total)
    return log, returns



def arrays(log, n_states):
    """The log as arrays, and the count of each pair (s, a)."""
    s, a, r, s2, done = (np.array(x) for x in zip(*log, strict=True))
    counts = np.zeros((n_states, 4))
    np.add.at(counts, (s, a), 1)
    return s, a, r, s2, done, counts


def fitted_q(log, n_states, iterations=200):
    """Fitted Q-iteration on a table: each sweep sets Q(s, a) to the mean of r + gamma max Q(s', .) over the log's
    transitions from (s, a). A pair the log never tried keeps its initial 0."""
    s, a, r, s2, done, counts = arrays(log, n_states)
    q = np.zeros((n_states, 4))
    for _ in range(iterations):
        total = np.zeros_like(q)
        np.add.at(total, (s, a), r + GAMMA * q.max(1)[s2] * ~done)
        q = np.where(counts > 0, total / np.maximum(counts, 1), q)
    residual = r + GAMMA * q.max(1)[s2] * ~done - q[s, a]
    return q, float(np.mean(residual**2))


def exact_q(env):
    """The true optimal Q, by value iteration on the grid's model."""
    P, r, terminal = env.arrays()
    q = np.zeros((env.n_states, 4))
    for _ in range(1000):
        q = r + GAMMA * P @ np.where(terminal, 0.0, q.max(1))
    return q


def play(env, q):
    """The return of the greedy policy of q, from the start, within the grid's 50 steps."""
    s, total, done = env.reset(), 0.0, False
    while not done:
        s, r, terminated, truncated, _ = env.step(int(q[s].argmax()))
        total, done = total + r, terminated or truncated
    return total



def first_moves(env, q, n=6):
    s, moves = env.reset(), []
    for _ in range(n):
        a = int(q[s].argmax())
        moves.append(f"{divmod(s, env.cols)} {'URDL'[a]}")
        s, *_ = env.step(a)
    return "; ".join(moves)


for name, env in (("cost of 1 a step", grid()),
                  ("reward of 1 at the goal", GridWorld(5, 5, walls=[(1, 1), (1, 3), (3, 1), (3, 2), (2, 3)],
                                                        rewards={(4, 4): 1.0}, limit=50))):
    log, _ = collect(env, logger(0.0), 200, 0)
    q, best = fitted_q(log, env.n_states)[0], exact_q(env)
    seen = arrays(log, env.n_states)[5] > 0
    live = np.zeros(env.n_states, bool)
    live[[c for c in range(env.n_states) if c not in env.walls and c not in env.rewards]] = True
    unseen = ~seen & live[:, None]
    print(f"{name}: Q - true Q on seen pairs {np.mean(q[seen] - best[seen]):+.2f}, on unseen pairs "
          f"{np.mean(q[unseen] - best[unseen]):+.2f}; greedy return {play(env, q):.2f} against {play(env, best):.2f}")
    print("  first moves:", first_moves(env, q))
