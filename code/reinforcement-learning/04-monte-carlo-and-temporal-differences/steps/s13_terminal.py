import numpy as np

STATES = 5  # A to E, numbered 0 to 4; stepping off either end ends the episode
START = 2


def walk(rng):
    """One episode as a list of (s, r, s'), with s' = None at the end. Only the right exit pays."""
    s, steps = START, []
    while True:
        to = s + int(rng.choice((-1, 1)))
        if to < 0 or to >= STATES:
            steps.append((s, float(to >= STATES), None))
            return steps
        steps.append((s, 0.0, to))
        s = to


def exact():
    """V = r + P V, solved exactly: the truth we measure against."""
    P = np.zeros((STATES, STATES))
    r = np.zeros(STATES)
    for s in range(STATES):
        if s > 0:
            P[s, s - 1] = 0.5
        if s < STATES - 1:
            P[s, s + 1] = 0.5
    r[STATES - 1] = 0.5
    return np.linalg.solve(np.eye(STATES) - P, r)


def rms(v, truth):
    return float(np.sqrt(((v - truth) ** 2).mean()))


def constant_mc(episodes, alpha, v0=0.5):
    """V(s) moves a fixed fraction towards the return, after the episode ends."""
    v = np.full(STATES, v0)
    for steps in episodes:
        g = 0.0
        for s, r, _ in reversed(steps):
            g = r + g
            v[s] += alpha * (g - v[s])
    return v


def td0(episodes, alpha, v0=0.5):
    """Mutant: the terminal is a state with a value of its own, and it learns."""
    v = np.full(STATES + 1, v0)  # index STATES is the terminal
    for steps in episodes:
        for s, r, to in steps:
            to = STATES if to is None else to
            v[s] += alpha * (r + v[to] - v[s])
            if to == STATES:
                v[to] += alpha * (r + v[to] - v[to])
    return v[:STATES]


truth = exact()
print("episodes   RMS error   V, A to E")
rng = np.random.default_rng(4)
episodes = [walk(rng) for _ in range(5000)]
for n in (100, 1000, 5000):
    v = td0(episodes[:n], 0.05)
    print(f"{n:8d} {rms(v, truth):10.3f}   {np.round(v, 2)}")
