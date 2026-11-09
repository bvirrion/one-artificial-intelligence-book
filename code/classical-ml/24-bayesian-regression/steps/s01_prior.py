import numpy as np

TRUE_W, NOISE = np.array([1.0, 0.2]), 0.5  # the line that makes the data, and the noise's standard deviation
PRIOR_SD = 1.0  # the prior: each weight is N(0, PRIOR_SD^2), independently


def features(x):
    """The basis of a line: a column of ones, then x."""
    return np.column_stack([np.ones_like(x), x])


def make_data(n=5, seed=0, low=0.0, high=4.0, w=TRUE_W):
    """n points with x uniform on [low, high] and y on the line plus Gaussian noise."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(low, high, n)
    return x, features(x) @ w + rng.normal(0, NOISE, n)


if __name__ == "__main__":
    x, y = make_data()
    print("x:", np.round(x, 2))
    print("y:", np.round(y, 2))
    lines = np.random.default_rng(1).normal(0, PRIOR_SD, (5, 2))
    print("five lines drawn from the prior: intercept, slope, value at x = 10")
    for w in lines:
        print(f"    {w[0]:+.2f}  {w[1]:+.2f}  {w[0] + 10 * w[1]:+.2f}")
