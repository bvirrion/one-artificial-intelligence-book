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


def posterior(Phi, y, noise=NOISE, prior_sd=PRIOR_SD):
    """Gaussian prior times Gaussian likelihood: the mean and covariance of the weights given the data."""
    precision = np.eye(Phi.shape[1]) / prior_sd**2 + Phi.T @ Phi / noise**2
    cov = np.linalg.inv(precision)
    return cov @ Phi.T @ y / noise**2, cov


if __name__ == "__main__":
    x, y = make_data()
    print("x:", np.round(x, 2))
    print("y:", np.round(y, 2))
    lines = np.random.default_rng(1).normal(0, PRIOR_SD, (5, 2))
    print("five lines drawn from the prior: intercept, slope, value at x = 10")
    for w in lines:
        print(f"    {w[0]:+.2f}  {w[1]:+.2f}  {w[0] + 10 * w[1]:+.2f}")
    mean, cov = posterior(features(x), y)
    sd = np.sqrt(np.diag(cov))
    print(f"posterior mean {np.round(mean, 3)}, standard deviations {np.round(sd, 3)},"
          f" correlation {cov[0, 1] / sd[0] / sd[1]:.3f}")
    print("least squares  ", np.round(np.linalg.lstsq(features(x), y, rcond=None)[0], 3))
    lines = np.random.default_rng(2).multivariate_normal(mean, cov, 4000)
    at10 = lines @ np.array([1.0, 10.0])
    print(f"4000 lines drawn from the posterior: at x = 10, mean {at10.mean():.2f}, sd {at10.std():.2f}")
    print(f"exact: mean {mean @ [1, 10]:.2f}, sd {np.sqrt(np.array([1, 10]) @ cov @ [1, 10]):.2f}")
