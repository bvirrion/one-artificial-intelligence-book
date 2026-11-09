"""Mahalanobis distance: squared, it has mean d, and it does not rank points as Euclidean distance does."""
import numpy as np

S = np.array([[2.0, 1.2], [1.2, 1.0]])


def mahalanobis(x, S):
    L = np.linalg.cholesky(S)
    y = np.linalg.solve(L, x.T)
    return (y ** 2).sum(axis=0) ** 0.5


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    for d in (2, 10, 100):
        B = rng.normal(size=(d, d))
        T = B @ B.T / d + np.eye(d)
        x = rng.multivariate_normal(np.zeros(d), T, size=200_000)
        print(f"d = {d:>3}: mean squared Mahalanobis distance {(mahalanobis(x, T) ** 2).mean():.3f}")
    along, across = np.array([[1.5, 0.9]]), np.array([[-0.6, 0.9]])
    for name, point in (("along the cloud ", along), ("across the cloud", across)):
        print(f"{name}: Euclidean {np.linalg.norm(point):.3f}  Mahalanobis {mahalanobis(point, S)[0]:.3f}")
    sample = rng.multivariate_normal([0, 0], S, size=1_000_000)
    for name, point in (("along the cloud ", along), ("across the cloud", across)):
        beyond = (mahalanobis(sample, S) > mahalanobis(point, S)[0]).mean()
        print(f"{name}: share of the sample at a larger Mahalanobis distance {beyond:.4f}")
