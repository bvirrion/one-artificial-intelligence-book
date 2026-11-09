import random

import numpy as np

ROWS, COLS = 4, 6  # a shorter cliff: a random walk has to reach the goal many times
START, GOAL = 18, 23
CLIFF = set(range(19, 23))
MOVES = ((-1, 0), (0, 1), (1, 0), (0, -1))  # up, right, down, left


def step(s, a):
    """One move: returns (next state, reward, terminated). A fall costs 100 and restarts."""
    r = min(max(divmod(s, COLS)[0] + MOVES[a][0], 0), ROWS - 1)
    c = min(max(s % COLS + MOVES[a][1], 0), COLS - 1)
    to = r * COLS + c
    if to in CLIFF:
        return START, -100.0, False
    return to, -1.0, to == GOAL


def path_of(q, limit=60):
    """Follow the greedy action of a table from the start: the squares visited."""
    s, seen, done = START, [START], False
    while not done and len(seen) <= limit:
        a = max(range(4), key=lambda a: q[s][a])
        s, _, done = step(s, a)
        seen.append(s)
    return seen


def draw(seen=()):
    for r in range(ROWS):
        row = [r * COLS + c for c in range(COLS)]
        print("".join("C" if s in CLIFF else "S" if s == START else "G" if s == GOAL
                      else "*" if s in seen else "." for s in row))


def optimal(sweeps=60):
    """Q* by value iteration, with no discount. Our ruler: no learner may read it."""
    q = [[0.0] * 4 for _ in range(ROWS * COLS)]
    for _ in range(sweeps):
        for s in range(ROWS * COLS):
            if s != GOAL and s not in CLIFF:
                for a in range(4):
                    to, r, done = step(s, a)
                    q[s][a] = r if done else r + max(q[to])
    return q


def act(q, s, eps, rng):
    """Epsilon-greedy, as in the bandits, with ties broken at random."""
    if rng.random() < eps:
        return rng.randrange(4)
    best = max(q[s])
    return rng.choice([a for a in range(4) if q[s][a] == best])


def table():
    return [[0.0] * 4 for _ in range(ROWS * COLS)]


def learn_from_random(rng, method, moves=40000, alpha=0.1):
    """Behaviour is uniformly random. Only the target differs between the two methods."""
    q = table()
    s, a = START, rng.randrange(4)
    for _ in range(moves):
        to, r, done = step(s, a)
        b = rng.randrange(4)
        after = q[to][b] if method == "sarsa" else max(q[to])
        target = r if done else r + after
        q[s][a] += alpha * (target - q[s][a])
        s, a = (START, rng.randrange(4)) if done else (to, b)
    return q


def random_policy_q(s=START):
    """Q of the uniformly random policy at one square, by a linear solve as in chapter 2."""
    live = [x for x in range(ROWS * COLS) if x != GOAL and x not in CLIFF]
    spot = {x: i for i, x in enumerate(live)}
    P, r = np.zeros((len(live), len(live))), np.zeros(len(live))
    for x in live:
        for a in range(4):
            to, reward, done = step(x, a)
            r[spot[x]] += reward / 4
            if not done:
                P[spot[x], spot[to]] += 0.25
    v = np.linalg.solve(np.eye(len(live)) - P, r)
    return [reward + (0.0 if done else v[spot[to]]) for to, reward, done in (step(s, a) for a in range(4))]


def spread(xs):
    xs = sorted(xs)
    return f"{xs[0]:7.1f} {xs[len(xs) // 2]:7.1f} {xs[-1]:7.1f}"


def greedy_return(q, limit=60):
    """The return of the greedy policy with no exploring. A loop stops at the limit."""
    s, total, done = START, 0.0, False
    for _ in range(limit):
        s, r, done = step(s, max(range(4), key=lambda a: q[s][a]))
        total += r
        if done:
            break
    return total


best = optimal()
print("method      test: low, median, high   value of the start: low, median, high")
for method in ("sarsa", "q-learning"):
    test, start = [], []
    for seed in range(100):
        q = learn_from_random(random.Random(seed), method)
        test.append(greedy_return(q))
        start.append(max(q[START]))
    print(f"{method:10s}  {spread(test)}   {spread(start)}")
print("Q* at the start:", max(best[START]))
print("the random policy's own best Q at the start:", round(max(random_policy_q()), 1))
q = learn_from_random(random.Random(0), "sarsa", moves=2000000, alpha=0.01)
print("SARSA, one run of 2,000,000 moves, step 0.01:", round(max(q[START]), 1))
