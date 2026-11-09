"""Exercise 7: the entropy of a = tanh(u), u ~ Normal(0, std), by quadrature; which std meets a target entropy?"""
import numpy as np


def squashed_entropy(std, mean=0.0):
    u = np.linspace(mean - 12 * std, mean + 12 * std, 200_001)
    density = np.exp(-0.5 * ((u - mean) / std) ** 2) / (std * np.sqrt(2 * np.pi))
    log_pi = np.log(density + 1e-300) - 2 * (np.log(2) - u - np.logaddexp(0, -2 * u))
    return float(np.sum(density * -log_pi) * (u[1] - u[0]))


stds = np.logspace(-2, 1, 31)
values = [squashed_entropy(s) for s in stds]
best = int(np.argmax(values))
print(f"largest entropy {values[best]:.4f} at std {stds[best]:.3f}; log 2 = {np.log(2):.4f}")
for target in (-1.0, -2.0):
    low, high = 1e-3, stds[best]
    for _ in range(60):
        mid = (low + high) / 2
        low, high = (mid, high) if squashed_entropy(mid) < target else (low, mid)
    print(f"target {target}: std {mid:.4f} at mean 0 (a Gaussian of that std has entropy "
          f"{0.5 * np.log(2 * np.pi * np.e * mid**2):.4f})")
