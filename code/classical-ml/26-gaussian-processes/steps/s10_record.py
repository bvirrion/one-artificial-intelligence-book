import numpy as np
from s08_evidence import rbf
from scipy.optimize import minimize


def record(seed=0):
    """Generated, not measured: 60 years of a monthly series built like an atmospheric record."""
    rng = np.random.default_rng(seed)
    t = 1960 + (np.arange(720) + 0.5) / 12
    u = t - 1960
    trend = 315 + 0.8 * u + 0.012 * u**2
    season = 3 * (1 + 0.005 * u) * np.sin(2 * np.pi * t) + 0.8 * np.sin(4 * np.pi * t + 1)
    wiggle = np.zeros(720)
    for i in range(1, 720):
        wiggle[i] = 0.95 * wiggle[i - 1] + 0.1 * rng.normal()  # slow irregularities, a year or two long
    return t, trend + season + wiggle + 0.2 * rng.normal(size=720)


def log_evidence(K, y):
    L = np.linalg.cholesky(K + 1e-8 * np.eye(len(y)))
    alpha = np.linalg.solve(L.T, np.linalg.solve(L, y))
    return -0.5 * y @ alpha - np.log(np.diag(L)).sum() - 0.5 * len(y) * np.log(2 * np.pi)


def fit(kernel, x, y, start):
    """Maximise the evidence over log hyperparameters; kernel(a, b, *params) includes the noise's role below."""
    def neg(v):
        p = np.exp(v)
        return -log_evidence(kernel(x, x, *p[:-1]) + p[-1] ** 2 * np.eye(len(x)), y)
    result = minimize(neg, np.log(start), method="L-BFGS-B", bounds=[(-7.0, 7.0)] * len(start))
    return np.exp(result.x), -result.fun


def forecast(kernel, params, x, y, x_new):
    *p, noise = params
    L = np.linalg.cholesky(kernel(x, x, *p) + (noise**2 + 1e-8) * np.eye(len(x)))
    K_s = kernel(x, x_new, *p)
    V = np.linalg.solve(L, K_s)
    mean = K_s.T @ np.linalg.solve(L.T, np.linalg.solve(L, y))
    var = np.diag(kernel(x_new, x_new, *p)) - (V**2).sum(0) + noise**2  # a new monthly value, noise included
    return mean, np.sqrt(var)


def report(name, mean, sd, truth):
    rmse = np.sqrt(np.mean((mean - truth) ** 2))
    inside = np.mean(np.abs(truth - mean) <= 1.6449 * sd)
    print(f"{name}: error of the hidden decade {rmse:.2f}, 90% intervals hold {inside:.2f}")


if __name__ == "__main__":
    t, y = record()
    train = t < 2010
    level = y[train].mean()
    kernel = lambda a, b, scale, length: rbf(a, b, length, scale)  # noqa: E731
    short = lambda a, b, scale: rbf(a, b, 1.0, scale)  # noqa: E731, the length-scale held at 1 year
    (s1, n1), ev1 = fit(short, t[train], y[train] - level, start=(10.0, 1.0))
    fitted, ev = fit(kernel, t[train], y[train] - level, start=(10.0, 5.0, 1.0))
    print(f"RBF, length-scale held at 1 year: scale {s1:.1f}, noise {n1:.2f}; log evidence {ev1:.1f}")
    print(f"RBF, all fitted: scale {fitted[0]:.1f}, length-scale {fitted[1]:.2f} years, noise {fitted[2]:.2f};"
          f" log evidence {ev:.1f}")
    for name, params in (("length 1 year", (s1, 1.0, n1)), ("all fitted   ", fitted)):
        mean, sd = forecast(kernel, params, t[train], y[train] - level, t[~train])
        report(name, mean + level, sd, y[~train])
        print(f"   forecast for 2010 {mean[:12].mean() + level:.1f}, for 2019 {mean[-12:].mean() + level:.1f};"
              f" actual {y[~train][:12].mean():.1f} and {y[-12:].mean():.1f}; training mean {level:.1f}")
