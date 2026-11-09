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


best = optimal()
print("best return from the start:", max(best[START]))
print("the fall from the start, up to the goal again:", best[START][1])
draw(path_of(best))
