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


truth = exact()
print("alpha    RMS after 10 and 100 episodes   (one run)")
rng = np.random.default_rng(2)
episodes = [walk(rng) for _ in range(100)]
for alpha in (0.01, 0.03, 0.1):
    a, b = constant_mc(episodes[:10], alpha), constant_mc(episodes, alpha)
    print(f"{alpha:5.2f} {rms(a, truth):10.3f} {rms(b, truth):10.3f}")
