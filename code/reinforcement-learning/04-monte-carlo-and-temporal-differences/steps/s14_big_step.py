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
    """V(s) moves towards r + V(s'), at every step. A next state of None has value 0."""
    v = np.full(STATES, v0)
    for steps in episodes:
        for s, r, to in steps:
            target = r if to is None else r + v[to]
            v[s] += alpha * (target - v[s])
    return v


truth = exact()
print("alpha    RMS at episode 100, 200, 300, 400, 500   mean over 100 runs at 500")
for alpha in (0.05, 0.5, 1.0):
    rng = np.random.default_rng(5)
    data = [walk(rng) for _ in range(500)]
    row = [rms(td0(data[:n], alpha), truth) for n in (100, 200, 300, 400, 500)]
    many = []
    for seed in range(100):
        rng = np.random.default_rng(seed)
        many.append(rms(td0([walk(rng) for _ in range(500)], alpha), truth))
    print(f"{alpha:5.2f} " + " ".join(f"{x:6.3f}" for x in row) + f" {np.mean(many):14.3f}")
print("alpha 1, the table after episodes 499 and 500:", td0(data[:499], 1.0), td0(data, 1.0))
