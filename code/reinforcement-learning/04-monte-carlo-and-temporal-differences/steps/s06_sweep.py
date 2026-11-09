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


def curves(method, alpha, episodes=100, runs=100):
    """RMS error after each episode, averaged over runs."""
    truth, out = exact(), np.zeros(episodes)
    for seed in range(runs):
        rng = np.random.default_rng(seed)
        data = [walk(rng) for _ in range(episodes)]
        for n in range(episodes):
            out[n] += rms(method(data[: n + 1], alpha), truth) / runs
    return out


print("method  alpha    after 10   after 100   (100 runs)")
for name, method, alphas in (("MC", constant_mc, (0.01, 0.02, 0.03, 0.04)), ("TD", td0, (0.05, 0.1, 0.15))):
    for alpha in alphas:
        c = curves(method, alpha)
        print(f"{name:6s} {alpha:6.2f} {c[9]:10.3f} {c[99]:11.3f}")
