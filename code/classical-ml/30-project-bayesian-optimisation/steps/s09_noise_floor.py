import numpy as np
from s02_random import random_search
from s05_loop import bayes_opt

LENGTHS = (0.1, 0.2, 0.3, 0.5, 0.8)
NOISES = (1e-6, 1e-3, 1e-2, 1e-1)  # a floor: no point is trusted to better than a variance of 1e-6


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
    print("seed   random, 40 tries   warm start, 10 more   Bayesian alone, 40 tries")
    rows = []
    for seed in range(10):
        U = np.vstack([random_search(seed)[0], np.random.default_rng(seed).random((8, 4))])
        v = bayes_opt(seed, tries=58, U0=U, surrogate=Surrogate)[1]
        rows.append((v[:40].max(), v.max(), bayes_opt(seed, surrogate=Surrogate)[1].max()))
        print(f"{seed:4d}   {rows[-1][0]:16.4f}   {rows[-1][1]:19.4f}   {rows[-1][2]:24.4f}")
    a, b, c = np.mean(rows, 0)
    print(f"mean   {a:16.4f}   {b:19.4f}   {c:24.4f}")
