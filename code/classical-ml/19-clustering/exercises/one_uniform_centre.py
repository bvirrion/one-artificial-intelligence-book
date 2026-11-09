"""Exercise 8: one centre drawn uniformly from a group A costs, on average, exactly twice the optimum on A."""
import numpy as np


def main(seed=0):
    A = np.random.default_rng(seed).normal(size=(9, 2))
    opt = ((A - A.mean(0)) ** 2).sum()
    costs = [((A - a) ** 2).sum() for a in A]  # every possible draw, each with probability 1/9
    return round(float(np.mean(costs) / opt), 12)


if __name__ == "__main__":
    print(main())
