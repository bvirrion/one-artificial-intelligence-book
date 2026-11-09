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
rng = np.random.default_rng(2)
episodes = [walk(rng) for _ in range(100)]
print("same episodes, alpha 0.1    after 10    after 100")
mc = [rms(constant_mc(episodes[:n], 0.1), truth) for n in (10, 100)]
td = [rms(td0(episodes[:n], 0.1), truth) for n in (10, 100)]
print(f"constant-alpha Monte Carlo {mc[0]:9.3f} {mc[1]:11.3f}")
print(f"TD(0)                      {td[0]:9.3f} {td[1]:11.3f}")
