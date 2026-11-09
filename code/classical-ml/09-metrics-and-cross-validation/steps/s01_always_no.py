import numpy as np


def faults(n, prevalence, seed=0):
    """A generated machine log: four sensors, and a rare fault that shifts the first two."""
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < prevalence).astype(int)
    X = rng.normal(size=(n, 4))
    X[:, 0] += 1.6 * y
    X[:, 1] += 1.2 * y
    return X, y


if __name__ == "__main__":
    X, y = faults(20000, 0.005)
    guess = np.zeros_like(y)
    print(f"faults {y.sum()} of {len(y)}")
    print(f"accuracy of always saying no: {np.mean(guess == y):.4f}")
