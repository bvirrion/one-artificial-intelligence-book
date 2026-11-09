"""Exercise 7: GAE is (1 - lambda) times the lambda-weighted sum of the k-step advantages."""
import numpy as np

rng = np.random.default_rng(0)
H, gamma, lam = 400, 0.9, 0.8
r, v = rng.normal(size=H), rng.normal(size=H + 1)
delta = r + gamma * v[1:] - v[:-1]
gae = sum((gamma * lam) ** k * delta[k] for k in range(H))


def k_step(k):
    return sum(gamma**i * r[i] for i in range(k)) + gamma**k * v[k] - v[0]


mix = (1 - lam) * sum(lam ** (k - 1) * k_step(k) for k in range(1, H + 1))
print(f"GAE {gae:.6f}; (1 - lambda) sum of lambda^(k-1) k-step advantages {mix:.6f}")
