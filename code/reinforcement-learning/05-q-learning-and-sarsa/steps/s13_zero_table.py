import random

ROWS, COLS = 4, 12
START, GOAL = 36, 47  # bottom left and bottom right
CLIFF = set(range(37, 47))  # every square between them
MOVES = ((-1, 0), (0, 1), (1, 0), (0, -1))  # up, right, down, left
FALL, STEP = -100.0, 0.0  # no cost per move: now only the goal pays


def step(s, a):
    """One move: returns (next state, reward, terminated). A fall costs 100 and restarts."""
    r = min(max(divmod(s, COLS)[0] + MOVES[a][0], 0), ROWS - 1)
    c = min(max(s % COLS + MOVES[a][1], 0), COLS - 1)
    to = r * COLS + c
    if to in CLIFF:
        return START, FALL, False
    return to, 1.0 if to == GOAL else STEP, to == GOAL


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


def first_best(q, s):
    """Greedy with no exploring. max() breaks every tie towards the first action."""
    return max(range(4), key=lambda a: q[s][a])


def run(choose, rng, limit=5000, episodes=50):
    q = table()
    for episode in range(episodes):
        s, done, moves = START, False, 0
        while not done and moves < limit:
            a = choose(q, s, rng)
            to, r, done = step(s, a)
            q[s][a] += 0.5 * ((r if done else r + 0.9 * max(q[to])) - q[s][a])
            s, moves = to, moves + 1
        if not done:
            return f"episode {episode} still running after {limit} moves"
    return f"{episodes} episodes done, last took {moves} moves"


rng = random.Random(0)
print("first action on ties: ", run(lambda q, s, rng: first_best(q, s), rng))
print("random action on ties:", run(lambda q, s, rng: act(q, s, 0.0, rng), rng))
STEP = -1.0  # the cost per move is back
print("first action, step -1:", run(lambda q, s, rng: first_best(q, s), rng))
