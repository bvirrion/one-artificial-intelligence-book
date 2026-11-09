"""KL between two Gaussians: the closed form against a Monte Carlo estimate."""
import numpy as np
from scipy.stats import norm


def kl_gauss(m1, s1, m2, s2):
    """KL(N(m1, s1^2) || N(m2, s2^2)) in nats."""
    return np.log(s2 / s1) + (s1 ** 2 + (m1 - m2) ** 2) / (2 * s2 ** 2) - 0.5


rng = np.random.default_rng(6)
for m1, s1, m2, s2 in ((0, 1, 1, 1), (0, 1, 0, 2), (0, 2, 0, 1)):
    x = rng.normal(m1, s1, 1_000_000)
    terms = norm.logpdf(x, m1, s1) - norm.logpdf(x, m2, s2)
    print(f"N({m1}, {s1}^2) vs N({m2}, {s2}^2): formula {kl_gauss(m1, s1, m2, s2):.4f}   "
          f"Monte Carlo {terms.mean():.4f} +- {terms.std() / np.sqrt(x.size):.4f} nats")
