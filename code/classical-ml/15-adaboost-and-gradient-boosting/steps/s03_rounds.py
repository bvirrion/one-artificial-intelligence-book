import numpy as np
from s02_by_hand import adaboost, score


def disc(n, seed):
    """Generated: points in a square, +1 inside a disc of area about 0.39 of it, -1 outside."""
    rng = np.random.default_rng(seed)
    X = rng.uniform(-1, 1, (n, 2))
    return X, np.where((X**2).sum(axis=1) < 0.5, 1, -1)


if __name__ == "__main__":
    Xa, ya = disc(1000, 0)
    Xb, yb = disc(5000, 1)
    rules, alphas, errors = adaboost(Xa, ya, 400)
    print("rounds  stump error  train error  test error")
    for t in (1, 2, 5, 10, 50, 100, 200, 400):
        train = np.mean(np.sign(score(rules[:t], alphas[:t], Xa)) != ya)
        test = np.mean(np.sign(score(rules[:t], alphas[:t], Xb)) != yb)
        print(f"{t:6d} {errors[t - 1]:12.3f} {train:12.3f} {test:11.3f}")
