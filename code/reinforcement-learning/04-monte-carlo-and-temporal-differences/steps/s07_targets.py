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


def targets(v, s=2, samples=20_000, seed=3):
    """Sample both targets at state s, with the table v held fixed."""
    rng, truth = np.random.default_rng(seed), exact()
    mc, td = [], []
    while len(mc) < samples:
        steps = walk(rng)
        g = steps[-1][1]  # the only reward is at the end
        for state, r, to in steps:
            if state == s:
                mc.append(g)
                td.append(r if to is None else r + v[to])
                break
    mc, td = np.array(mc), np.array(td)
    for name, x in (("Monte Carlo", mc), ("TD", td)):
        print(f"  {name:12s} bias {x.mean() - truth[s]:+.4f}   variance {x.var():.4f}")


print("at state C, with the table equal to the truth:")
targets(exact())
