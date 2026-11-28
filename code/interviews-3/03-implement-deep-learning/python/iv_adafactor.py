import numpy as np


class FactoredSecondMoment:
    """Second-moment estimate for an (m, n) gradient from a row vector and a
    column vector: m + n numbers instead of m * n."""

    def __init__(self, shape, beta2=0.999, eps=1e-30):
        self.r, self.c = np.zeros(shape[0]), np.zeros(shape[1])
        self.beta2, self.eps, self.t = beta2, eps, 0

    def update(self, g):
        """Fold in g and return the scaled step g / sqrt(v_hat)."""
        self.t += 1
        b, g2 = self.beta2, g * g + self.eps
        self.r = b * self.r + (1 - b) * g2.mean(1)  # row means of g^2
        self.c = b * self.c + (1 - b) * g2.mean(0)  # column means of g^2
        corr = 1 - b**self.t  # the same bias correction as Adam's
        v_hat = np.outer(self.r, self.c) / self.r.mean() / corr
        return g / np.sqrt(v_hat)
