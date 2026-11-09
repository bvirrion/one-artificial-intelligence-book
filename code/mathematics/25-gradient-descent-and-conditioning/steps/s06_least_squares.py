"""Least squares is a bowl: its Hessian is 2 X^T X / n, so the data set its condition number."""
import numpy as np


def least_squares(x, y):
    """Loss, gradient and Hessian of the mean squared error of x @ w against y."""
    n = len(y)
    return (lambda w: np.mean((x @ w - y) ** 2)), (lambda w: 2 * x.T @ (x @ w - y) / n), 2 * x.T @ x / n


def run(x, y, steps, tolerance=1e-10):
    """Gradient descent at rate 1 / (largest curvature); the step at which the loss is within tolerance of the best."""
    loss, grad, hessian = least_squares(x, y)
    curvatures = np.linalg.eigvalsh(hessian)
    best = loss(np.linalg.lstsq(x, y, rcond=None)[0])
    w = np.zeros(x.shape[1])
    for t in range(steps):
        if loss(w) - best < tolerance * max(best, 1.0):
            return curvatures, t, w
        w = w - grad(w) / curvatures[-1]
    return curvatures, None, w


if __name__ == "__main__":
    rng = np.random.default_rng(6)
    x = rng.normal(size=(200, 2))
    y = x @ np.array([2.0, -1.0]) + 0.1 * rng.normal(size=200)
    curvatures, steps, w = run(x, y, 10_000)
    print(f"curvatures {np.round(curvatures, 4)}   k = {curvatures[-1] / curvatures[0]:.3f}")
    print(f"converged in {steps} steps: w = {np.round(w, 4)}")
    print(f"np.linalg.lstsq:       w = {np.round(np.linalg.lstsq(x, y, rcond=None)[0], 4)}")
