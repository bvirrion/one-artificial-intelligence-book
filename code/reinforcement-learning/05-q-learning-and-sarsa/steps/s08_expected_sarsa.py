import random

ROWS, COLS = 4, 12
START, GOAL = 36, 47  # bottom left and bottom right
CLIFF = set(range(37, 47))  # every square between them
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


def act(q, s, eps, rng):
    """Epsilon-greedy, as in the bandits, with ties broken at random."""
    if rng.random() < eps:
        return rng.randrange(4)
    best = max(q[s])
    return rng.choice([a for a in range(4) if q[s][a] == best])


def table():
    return [[0.0] * 4 for _ in range(ROWS * COLS)]


def sarsa(rng, episodes=500, alpha=0.5, eps=0.1):
    q = table()
    returns = []
    for _ in range(episodes):
        s, done, total = START, False, 0.0
        a = act(q, s, eps, rng)
        while not done:
            to, r, done = step(s, a)
            b = act(q, to, eps, rng)
            target = r if done else r + q[to][b]
            q[s][a] += alpha * (target - q[s][a])
            s, a = to, b
            total += r
        returns.append(total)
    return q, returns


def expected_sarsa(rng, episodes=500, alpha=0.5, eps=0.1):
    q = table()
    returns = []
    for _ in range(episodes):
        s, done, total = START, False, 0.0
        while not done:
            a = act(q, s, eps, rng)
            to, r, done = step(s, a)
            best = max(q[to])
            ties = [b for b in range(4) if q[to][b] == best]
            mean = sum(q[to]) / 4
            greedy = sum(q[to][b] for b in ties) / len(ties)
            target = r if done else r + eps * mean + (1 - eps) * greedy
            q[s][a] += alpha * (target - q[s][a])
            s = to
            total += r
        returns.append(total)
    return q, returns


def q_learning(rng, episodes=500, alpha=0.5, eps=0.1):
    q = table()
    returns = []
    for _ in range(episodes):
        s, done, total = START, False, 0.0
        while not done:
            a = act(q, s, eps, rng)
            to, r, done = step(s, a)
            target = r if done else r + max(q[to])
            q[s][a] += alpha * (target - q[s][a])
            s = to
            total += r
        returns.append(total)
    return q, returns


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


print("mean return over 200 episodes, median of 100 runs")
print("alpha   SARSA  expected  Q-learning")
for alpha in (0.1, 0.5, 0.9, 1.0):
    row = [f"{alpha:5.1f}"]
    for learn in (sarsa, expected_sarsa, q_learning):
        means = [sum(learn(random.Random(seed), 200, alpha)[1]) / 200 for seed in range(100)]
        row.append(f"{sorted(means)[50]:7.1f}")
    print(" ".join(row))
