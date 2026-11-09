import numpy as np


def make_rentals(seed=0, days=730):
    """Chapter 6's generated table of daily bicycle rentals, copied unchanged: no real city is behind it."""
    rng = np.random.default_rng(seed)
    day = np.arange(days)
    year = (day >= 365).astype(int)
    temp = np.clip(0.5 + 0.28 * np.cos(2 * np.pi * (day - 200) / 365) + rng.normal(0, 0.08, days), 0, 1)
    rng.normal(0, 0.006, days)  # chapter 6's feel column: unused, drawn so that the random stream matches
    workday = (day % 7 < 5).astype(int)
    weather = rng.choice(3, days, p=[0.6, 0.3, 0.1])
    mean = 500 + 5000 * temp - 20000 * np.maximum(temp - 0.55, 0) ** 2 + 1800 * year
    mean = mean + 300 * workday - np.array([0, 500, 1900])[weather]
    count = mean + rng.normal(0, 150 + 0.12 * mean.clip(0))  # planted: the noise grows with the count
    X = np.column_stack([np.ones(days), temp, temp**2, year, workday, weather == 1, weather == 2]).astype(float)
    order = np.random.default_rng(0).permutation(days)  # chapter 6's split: three quarters to train
    return X, count.clip(0).round(), order[:547], order[547:]


def log_evidence(X, y, noise, prior_sd):
    L = np.linalg.cholesky(noise**2 * np.eye(len(y)) + prior_sd**2 * X @ X.T)
    a = np.linalg.solve(L, y)
    return -0.5 * a @ a - np.log(np.diag(L)).sum() - 0.5 * len(y) * np.log(2 * np.pi)


if __name__ == "__main__":
    X, y, train, test = make_rentals()
    w = np.linalg.lstsq(X[train], y[train], rcond=None)[0]
    sigma = np.sqrt(np.sum((y[train] - X[train] @ w) ** 2) / (len(train) - X.shape[1]))
    prior_sd, noises = 5000.0, np.arange(300, 1001, 10.0)
    noise = noises[np.argmax([log_evidence(X[train], y[train], s, prior_sd) for s in noises])]
    cov = np.linalg.inv(np.eye(7) / prior_sd**2 + X[train].T @ X[train] / noise**2)
    mean = cov @ X[train].T @ y[train] / noise**2
    sd = np.sqrt(noise**2 + np.einsum("ij,jk,ik->i", X[test], cov, X[test]))
    plug = np.abs(y[test] - X[test] @ w) <= 1.6449 * sigma
    bayes = np.abs(y[test] - X[test] @ mean) <= 1.6449 * sd
    print(f"chapter 6: residual sd {sigma:.0f}; 90% intervals hold for {plug.mean():.3f} of test days")
    print(f"Bayesian: noise sd {noise:.0f} by the evidence; sd {sd.min():.0f} to {sd.max():.0f};"
          f" intervals hold for {bayes.mean():.3f}")
    third = np.argsort(np.argsort(X[test] @ mean)) * 3 // len(test)
    print("held, by third of predicted count, low to high:",
          " ".join(f"{bayes[third == k].mean():.3f}" for k in range(3)))
