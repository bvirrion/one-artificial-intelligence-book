import numpy as np
from s02_random import MARKS
from s05_loop import bayes_opt
from s09_noise_floor import Surrogate


def mean_only(mean, sd, best):
    """An acquisition that ignores the uncertainty: try where the surrogate's mean is highest."""
    return mean


def spread(U):
    """Median distance from each chosen try to the nearest earlier one."""
    return np.median([np.min(np.linalg.norm(U[:i] - U[i], axis=1)) for i in range(8, len(U))])


if __name__ == "__main__":
    print("Bayesian optimisation, 10 seeds of 40 tries; best CV AUC so far, mean over seeds")
    print("acquisition    " + "".join(f"{m:8d}" for m in MARKS) + "   distance to the nearest earlier try")
    for name, acquisition in (("expected impr.", None), ("mean only", mean_only)):
        kw = {} if acquisition is None else {"acquisition": acquisition}
        runs = [bayes_opt(seed, surrogate=Surrogate, **kw) for seed in range(10)]
        best = np.array([np.maximum.accumulate(v) for _, v in runs])
        print(f"{name:14s} " + "".join(f"{best[:, m - 1].mean():8.4f}" for m in MARKS)
              + f"   {np.median([spread(U) for U, _ in runs]):.3f}")
