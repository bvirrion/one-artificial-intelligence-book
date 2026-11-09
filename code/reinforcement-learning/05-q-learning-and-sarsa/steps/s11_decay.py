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


def sarsa_decay(rng, episodes=500, alpha=0.5, power=1.0, c=0.9):
    q = table()
    visits = [0] * (ROWS * COLS)
    returns = []
    for _ in range(episodes):
        s, done, total = START, False, 0.0
        visits[s] += 1
        a = act(q, s, c / visits[s] ** power, rng)
        while not done:
            to, r, done = step(s, a)
            visits[to] += 1
            b = act(q, to, c / visits[to] ** power, rng)
            target = r if done else r + q[to][b]
            q[s][a] += alpha * (target - q[s][a])
            s, a = to, b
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


print("rule  episodes  online, last 100: low, median, high  test: low, median, high  best")
RULES = (("0.1", lambda rng, n: sarsa(rng, n)),
         ("0.9/n", lambda rng, n: sarsa_decay(rng, n)),
         ("0.9/n^.5", lambda rng, n: sarsa_decay(rng, n, power=0.5)))
for name, learn in RULES:
    for episodes in (500, 3000):
        online, test = [], []
        for seed in range(100):
            q, returns = learn(random.Random(seed), episodes)
            online.append(sum(returns[-100:]) / 100)
            test.append(greedy_return(q))
        print(f"{name:9s} {episodes:5d}  {spread(online)}  {spread(test)}  {test.count(-13.0):3d}")
