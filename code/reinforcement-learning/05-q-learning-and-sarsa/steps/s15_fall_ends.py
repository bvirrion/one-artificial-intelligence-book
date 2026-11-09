import random

ROWS, COLS = 4, 12
START, GOAL = 36, 47  # bottom left and bottom right
CLIFF = set(range(37, 47))  # every square between them
MOVES = ((-1, 0), (0, 1), (1, 0), (0, -1))  # up, right, down, left
FALL, FALL_ENDS = 100.0, False


def step(s, a):
    """One move: returns (next state, reward, terminated). A fall costs 100 and restarts."""
    r = min(max(divmod(s, COLS)[0] + MOVES[a][0], 0), ROWS - 1)
    c = min(max(s % COLS + MOVES[a][1], 0), COLS - 1)
    to = r * COLS + c
    if to in CLIFF:
        return START, -FALL, FALL_ENDS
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


print("cost  fall ends  Q(start, right)  online, last 100  greedy return")
for FALL, FALL_ENDS in ((100.0, False), (100.0, True), (10.0, False), (10.0, True)):
    q, returns = q_learning(random.Random(0))
    s, total, done, moves = START, 0.0, False, 0
    while not done and moves < 60:
        s, r, done = step(s, max(range(4), key=lambda a: q[s][a]))
        total, moves = total + r, moves + 1
    online = sum(returns[-100:]) / 100
    print(f"{FALL:4.0f}  {FALL_ENDS!s:9s}  {q[START][1]:15.1f}  {online:16.1f}  {total:13.1f}")
