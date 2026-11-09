import numpy as np
from s01_objective import objective
from s02_random import MARKS
from s05_loop import bayes_opt
from s09_noise_floor import Surrogate


def draw(seed, n, dim):
    """n points of a dim-dimensional cube; the first four coordinates are those of the four-knob runs."""
    relevant = np.random.default_rng(seed).random((n, 4))
    return np.hstack([relevant, np.random.default_rng(1000 + seed).random((n, dim - 4))])


if __name__ == "__main__":
    print("16 coordinates added that the objective ignores; 10 seeds of 40 tries, best CV AUC so far, mean")
    print("search in 20 dimensions" + "".join(f"{m:8d}" for m in MARKS))
    rs = np.array([np.maximum.accumulate([objective(u) for u in draw(seed, 40, 20)]) for seed in range(10)])
    bo = np.array([np.maximum.accumulate(bayes_opt(seed, U0=draw(seed, 8, 20), surrogate=Surrogate)[1])
                   for seed in range(10)])
    for name, best in (("random", rs), ("Bayesian", bo)):
        print(f"{name:22s} " + "".join(f"{best[:, m - 1].mean():8.4f}" for m in MARKS))
    U, v = bayes_opt(0, U0=draw(0, 8, 20), surrogate=Surrogate)
    print(f"seed 0 in 20 dimensions: last length-scale {Surrogate(U, v).length},"
          f" noise {Surrogate(U, v).noise}")
