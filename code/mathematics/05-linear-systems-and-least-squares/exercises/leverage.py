"""Weekend problem: the leverages of a hand fit, and the trace rule on other data."""
import numpy as np


def fit_and_leverage(X, y):
    P = X @ np.linalg.inv(X.T @ X) @ X.T
    w = np.linalg.solve(X.T @ X, X.T @ y)
    return w, y - X @ w, np.diag(P)


if __name__ == "__main__":
    x = np.array([0.0, 1.0, 2.0, 3.0])
    y = np.array([1.0, 3.0, 2.0, 5.0])
    X = np.column_stack([np.ones(4), x])
    w, r, h = fit_and_leverage(X, y)
    print("X.T @ X:", (X.T @ X).tolist(), " X.T @ y:", (X.T @ y).tolist())
    print("w:", w.round(6))
    print("residuals:", r.round(6))
    print("leverages:", h.round(6), " sum:", h.sum().round(6))

    rng = np.random.default_rng(3)
    Z = np.column_stack([np.ones(30), rng.normal(size=(30, 3))])
    v = rng.normal(size=30)
    w2, r2, h2 = fit_and_leverage(Z, v)
    print("second dataset, 30 points, 4 parameters: sum", h2.sum().round(10), "max", h2.max().round(4))

    for far in (3.0, 10.0, 100.0, 1000.0):
        x3 = np.array([0.0, 1.0, 2.0, far])
        X3 = np.column_stack([np.ones(4), x3])
        _, r3, h3 = fit_and_leverage(X3, y)
        print(f"last point at x = {far:>6}: leverage {h3[3]:.6f}, residual {r3[3]:+.6f}, sum {h3.sum():.4f}")

    out = []
    for i in range(4):
        keep = np.arange(4) != i
        wi = np.linalg.solve(X[keep].T @ X[keep], X[keep].T @ y[keep])
        out.append(y[i] - X[i] @ wi)
    print("left-out errors:", np.round(out, 6))
    print("r / (1 - h):    ", (r / (1 - h)).round(6))
