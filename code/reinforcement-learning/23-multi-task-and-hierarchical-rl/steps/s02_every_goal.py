import numpy as np

SIZE = 7  # an open room of 7 x 7 cells; the start is the centre
MOVES = np.array([(-1, 0), (0, 1), (1, 0), (0, -1)])
CORNERS = [0, SIZE - 1, SIZE * (SIZE - 1), SIZE * SIZE - 1]


def move(s, a):
    r, c = np.clip(np.array(divmod(s, SIZE)) + MOVES[a], 0, SIZE - 1)
    return r * SIZE + c


def distance(s, g):
    return sum(abs(np.array(divmod(s, SIZE)) - np.array(divmod(g, SIZE))))


def solved(Q, g, start):
    """Does the greedy policy for goal g walk from start to g by a shortest path, with no ties on the way?"""
    s = start
    for _ in range(distance(start, g)):
        if (Q[g, s] == Q[g, s].max()).sum() > 1:
            return False
        s = move(s, Q[g, s].argmax())
    return s == g


def train(goals, steps, every_goal=False, seed=0, eps=0.2, lr=0.5, gamma=0.9):
    """Q-learning on Q[g, s, a]: episodes aimed at goals drawn from `goals`, 30 steps at most. With every_goal, each
    transition updates the table of every goal, with that goal's reward. Returns Q and the step at which each goal of
    the room was first solved (-1 if never)."""
    rng, n = np.random.default_rng(seed), SIZE * SIZE
    Q, first = np.zeros((n, n, 4)), np.full(n, -1)
    start, t = n // 2, 0
    while t < steps:
        g, s = rng.choice(goals), start
        for _ in range(30):
            a = rng.integers(4) if rng.random() < eps else rng.choice(np.flatnonzero(Q[g, s] == Q[g, s].max()))
            s2, t = move(s, a), t + 1
            h = np.arange(n) if every_goal else np.array([g])  # the goals this transition teaches
            target = np.where(h == s2, 0.0, -1 + gamma * Q[h, s2].max(1))  # each goal's own reward and end
            Q[h, s, a] += lr * (target - Q[h, s, a])
            s = s2
            if s == g:
                break
        for h in np.flatnonzero(first < 0):  # after each episode: which goals are solved now
            if h != start and solved(Q, h, start):
                first[h] = t
    return Q, first


Q, first = train(CORNERS, 20_000, every_goal=True)
for g in CORNERS:
    print(f"goal {g:2d}, a corner: solved after {first[g]:,} steps")
print(f"goals solved of the {SIZE * SIZE - 1} in the room: {(first >= 0).sum()}, the last after {first.max():,} steps; "
      f"{(first[np.setdiff1d(np.arange(SIZE * SIZE), CORNERS)] >= 0).sum()} of them never commanded")
