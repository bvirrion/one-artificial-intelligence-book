"""Exercise: the q that minimises the cross-entropy is p."""
import numpy as np
from scipy.optimize import minimize

q = np.linspace(0.001, 0.999, 999)
for p in (0.3, 0.8):
    loss = -(p * np.log(q) + (1 - p) * np.log(1 - q))
    print(f"p = {p}: best q on the grid {q[loss.argmin()]:.3f}, loss there {loss.min():.4f} nats")

rng = np.random.default_rng(5)
p = rng.dirichlet(np.ones(4))


def cross_entropy(z):
    log_q = z - np.log(np.exp(z).sum())
    return -(p * log_q).sum()


z = minimize(cross_entropy, np.zeros(4)).x
q = np.exp(z) / np.exp(z).sum()
print("p:", np.round(p, 4))
print("q:", np.round(q, 4))
print(f"largest gap {np.abs(p - q).max():.1e}")
