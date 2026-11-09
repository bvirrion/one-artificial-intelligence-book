"""Exercise 5: four chains from scattered starts, and the potential scale reduction R-hat of the slope."""
import numpy as np
from s02_laplace import make_data
from s03_metropolis import metropolis

STARTS = ((-3.0, -2.0), (5.0, 8.0), (-3.0, 8.0), (5.0, -2.0))


def rhat(chains):
    """Gelman and Rubin: compare the spread between chains' means with the spread within each chain."""
    m, n = chains.shape
    between = n * chains.mean(1).var(ddof=1)
    within = chains.var(1, ddof=1).mean()
    return np.sqrt(((n - 1) / n * within + between / n) / within)


def main():
    x, y = make_data()
    out = {}
    for step in (0.02, 1.0):
        chains = np.array([metropolis(x, y, step=step, n=4000, start=s, seed=i)[0][2000:, 1]
                           for i, s in enumerate(STARTS)])
        out[step] = (round(rhat(chains), 3), np.round(chains.mean(1), 2).tolist())
    return out


if __name__ == "__main__":
    print(main())
