"""Weekend problem: one decision, safe or risky, in closed form. Safe pays -1. Risky pays 0 with probability p and
-L otherwise. Exact inference values risky at alpha log(p + (1 - p) exp(-L / alpha)); with the dynamics fixed, at its
mean, -(1 - p) L."""
import numpy as np

p, L = 0.1, 10.0
mean, var = -(1 - p) * L, p * (1 - p) * L**2
print(f"p {p}, L {L}: mean of risky {mean:.3f}, variance {var:.3f}")
for alpha in (0.1, 1.0, 3.0, 10.0, 100.0):
    exact = alpha * np.log(p + (1 - p) * np.exp(-L / alpha))
    gap = exact - mean
    posterior = p / (p + (1 - p) * np.exp(-L / alpha))
    choose_exact = np.exp(exact / alpha) / (np.exp(exact / alpha) + np.exp(-1 / alpha))
    choose_fixed = np.exp(mean / alpha) / (np.exp(mean / alpha) + np.exp(-1 / alpha))
    print(f"alpha {alpha:6.1f}: exact value of risky {exact:8.4f}; optimism gap {gap:7.4f}; variance / (2 alpha) "
          f"{var / (2 * alpha):7.4f}; posterior p(jackpot) {posterior:.4f}; p(risky): exact {choose_exact:.4f}, "
          f"fixed {choose_fixed:.4f}")
print(f"small alpha limit of the exact value: max outcome 0; of the gap: 0 - mean = {-mean:.1f}")
p_star = np.exp(-1 / 0.1)  # exact prefers risky when alpha log(p + ...) > -1, about p > exp(-1 / alpha)
print(f"at alpha 0.1, exact inference prefers risky when p > about exp(-10) = {p_star:.2e}; fixed when p > "
      f"{1 - 1 / L:.2f}")
for p2 in (1e-5, 5e-5, 1e-4):
    v = 0.1 * np.log(p2 + (1 - p2) * np.exp(-L / 0.1))
    print(f"  p {p2:.0e}: exact value of risky {v:.4f} against safe -1")
p2 = 1e-4
exact = 0.1 * np.log(p2 + (1 - p2) * np.exp(-L / 0.1))
for name, value in (("exact", exact), ("fixed", -(1 - p2) * L)):
    risky = 1 / (1 + np.exp((-1 - value) / 0.1))
    print(f"p 1e-4, alpha 0.1, {name}: takes risky with {risky:.4f}; expected return "
          f"{risky * -(1 - p2) * L + (1 - risky) * -1:.4f}")
gaps = [a * np.log(p + (1 - p) * np.exp(-L / a)) + (1 - p) * L for a in np.geomspace(0.01, 1000, 200)]
print(f"gap decreasing in alpha on 0.01 to 1,000: {bool(np.all(np.diff(gaps) < 0))}")
