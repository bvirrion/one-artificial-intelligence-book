"""Exercise 4: choosing the best of k guessing rules; the slack that keeps 95 percent coverage."""
import numpy as np


def rows_needed(eps=0.05, delta=0.05, k=1):
    return int(np.ceil(np.log(2 * k / delta) / (2 * eps**2)))


def coverage(m, k=1000, eps=0.05, runs=4000, seed=0):
    """Each rule's training error is Binomial(m, 1/2) / m; the bound holds when the best is within eps of 1/2."""
    rng = np.random.default_rng(seed)
    best = rng.binomial(m, 0.5, (runs, k)).min(1) / m
    return float(np.mean(0.5 <= best + eps))


if __name__ == "__main__":
    one, many = rows_needed(), rows_needed(k=1000)
    print(one, many, coverage(one), coverage(many))
