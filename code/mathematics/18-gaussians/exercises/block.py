"""The block formula for a conditional, against the slice, and against the inverse of the covariance."""
import numpy as np

mu = np.array([1.0, -1.0, 2.0])
S = np.array([[2.0, 1.2, 0.5], [1.2, 1.0, 0.3], [0.5, 0.3, 1.5]])
KEEP, GIVEN = [0], [1, 2]


def conditional(mu, S, keep, given, b):
    S_kk = S[np.ix_(keep, keep)]
    S_kg = S[np.ix_(keep, given)]
    S_gg = S[np.ix_(given, given)]
    gain = np.linalg.solve(S_gg, S_kg.T).T
    return mu[keep] + gain @ (b - mu[given]), S_kk - gain @ S_kg.T


if __name__ == "__main__":
    b = np.array([0.0, 1.0])
    mean, variance = conditional(mu, S, KEEP, GIVEN, b)
    print("formula: mean", mean.round(4), " variance", variance.round(4))
    print("1 / (top entry of the inverse of S):", (1 / np.linalg.inv(S)[0, 0]).round(4))
    rng = np.random.default_rng(0)
    x = rng.multivariate_normal(mu, S, size=8_000_000)
    near = np.abs(x[:, 1] - b[0]) < 0.05
    near &= np.abs(x[:, 2] - b[1]) < 0.05
    print(f"slice: {near.sum()} rows, mean {x[near, 0].mean():.4f}  variance {x[near, 0].var():.4f}")
