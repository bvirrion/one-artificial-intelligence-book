"""The goal of the project, written before anything else: every method against the exact answer."""


def grids():
    raise NotImplementedError("Stage 1 builds the environments")


def gap(env, q, gamma):
    raise NotImplementedError("Stage 2 builds the exact answer")


def train(env, method, seed):
    raise NotImplementedError("Stage 3 builds the methods")


def acceptance(methods, seeds, tol):
    """Every method, on every grid, over all seeds: the median gap must be below tol."""
    failures = []
    for name, (env, gamma) in grids().items():
        for method in methods:
            gaps = sorted(gap(env, train(env, method, seed), gamma) for seed in seeds)
            if gaps[len(gaps) // 2] >= tol:
                failures.append((name, method, gaps[len(gaps) // 2]))
    return failures


try:
    print("failures:", acceptance(["sarsa", "q"], range(20), tol=0.01))
except NotImplementedError as error:
    print("not yet:", error)
