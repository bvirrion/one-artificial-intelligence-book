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


def slip(s, a, rng, chance=0.1):
    """The same move, but with some chance a uniformly random move happens instead."""
    return step(s, rng.randrange(4) if rng.random() < chance else a)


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
            to, r, done = slip(s, a, rng)
            b = act(q, to, eps, rng)
            target = r if done else r + q[to][b]
            q[s][a] += alpha * (target - q[s][a])
            s, a = to, b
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
            to, r, done = slip(s, a, rng)
            target = r if done else r + max(q[to])
            q[s][a] += alpha * (target - q[s][a])
            s = to
            total += r
        returns.append(total)
    return q, returns


def spread(xs):
    xs = sorted(xs)
    return f"{xs[0]:7.1f} {xs[len(xs) // 2]:7.1f} {xs[-1]:7.1f}"


def interval(xs, rng, n=1000):
    """A 95 percent bootstrap interval for the median, as in Book 1, chapter 21."""
    meds = sorted(sorted(rng.choices(xs, k=len(xs)))[len(xs) // 2] for _ in range(n))
    return f"[{meds[25]:.1f}, {meds[975]:.1f}]"


def greedy_return(q, rng, limit=200, episodes=20):
    """The mean return of the greedy policy on the slippery cliff, with no exploring."""
    total = 0.0
    for _ in range(episodes):
        s, done, moves = START, False, 0
        while not done and moves < limit:
            s, r, done = slip(s, max(range(4), key=lambda a: q[s][a]), rng)
            total, moves = total + r, moves + 1
    return total / episodes


print("slip 0.1: method, online last 100: low, median, high; greedy test: low, median, high")
for name, learn in (("SARSA", sarsa), ("Q-learning", q_learning)):
    online, test = [], []
    for seed in range(100):
        rng = random.Random(seed)
        q, returns = learn(rng)
        online.append(sum(returns[-100:]) / 100)
        test.append(greedy_return(q, rng))
    print(f"{name:10s}  {spread(online)}    {spread(test)}")
    rng = random.Random(0)
    print(f"{'':10s}  median interval {interval(online, rng)}, test {interval(test, rng)}")
