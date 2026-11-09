import numpy as np
from s02_random import random_search

LENGTHS = (0.1, 0.2, 0.3, 0.5, 0.8)
NOISES = (0.0, 1e-3, 1e-2, 1e-1)  # variances, in units of the standardised scores; 0: the objective is deterministic


def kernel(A, B, length):
    """The squared-exponential kernel of chapter 26, on points of the cube."""
    return np.exp(-0.5 * ((A[:, None, :] - B[None, :, :]) ** 2).sum(-1) / length**2)


class Surrogate:
    """A Gaussian process on the standardised scores, its length-scale and noise chosen by the evidence."""

    def __init__(self, U, v):
        self.U, self.mu, self.sd = U, v.mean(), v.std()
        z = (v - self.mu) / self.sd
        best = -np.inf
        for length in LENGTHS:
            for noise in NOISES:
                L = np.linalg.cholesky(kernel(U, U, length) + noise * np.eye(len(U)))
                alpha = np.linalg.solve(L.T, np.linalg.solve(L, z))
                evidence = -0.5 * z @ alpha - np.log(np.diag(L)).sum()  # log evidence, less a constant
                if evidence > best:
                    best, self.length, self.noise, self.L, self.alpha = evidence, length, noise, L, alpha

    def predict(self, C):
        """Mean and standard deviation of the score at each row of C."""
        k = kernel(C, self.U, self.length)
        w = np.linalg.solve(self.L, k.T)
        return self.mu + self.sd * (k @ self.alpha), self.sd * np.sqrt(np.clip(1 - (w**2).sum(0), 1e-12, None))


if __name__ == "__main__":
    rng = np.random.default_rng(1)
    U, C = rng.random((30, 4)), rng.random((500, 4))
    known = lambda P: -((P - 0.3) ** 2).sum(1)  # noqa: E731
    gp = Surrogate(U, known(U))
    m, s = gp.predict(C)
    print(f"known function, 30 points: length-scale {gp.length}, noise {gp.noise}")
    print(f"on 500 new points: error sd {np.std(m - known(C)):.4f} against spread {np.std(known(C)):.4f},"
          f" {np.mean(np.abs(m - known(C)) < 2 * s):.0%} within two sd")
    U, v = random_search(0)
    gp = Surrogate(U[:30], v[:30])
    m, s = gp.predict(U[30:])
    print(f"objective, first 30 random tries of seed 0: length-scale {gp.length}, noise {gp.noise}")
    print("try   predicted   sd       actual")
    for i in range(10):
        print(f"{31 + i:3d}   {m[i]:.4f}   {s[i]:.4f}   {v[30 + i]:.4f}")
    print(f"error sd {np.std(m - v[30:]):.4f} against spread {np.std(v[30:]):.4f};"
          f" {np.sum(np.abs(m - v[30:]) < 2 * s)} of 10 within two sd")
