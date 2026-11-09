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


def every_visit(episodes):
    """The running average of the return seen after each visit to a state."""
    total, count = np.zeros(STATES), np.zeros(STATES)
    for steps in episodes:
        g = 0.0
        for s, r, _ in reversed(steps):
            g = r + g  # no discount here: the episode ends and the pay is at the end
            total[s] += g
            count[s] += 1
    return total / np.maximum(count, 1)


truth = exact()
rng = np.random.default_rng(1)
episodes = [walk(rng) for _ in range(1000)]
for n in (10, 100, 1000):
    v = every_visit(episodes[:n])
    print(f"{n:5d} episodes: {np.round(v, 3)}  RMS error {rms(v, truth):.3f}")
