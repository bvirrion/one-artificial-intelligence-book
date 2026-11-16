"""Weekend problem: the price of seeing. Uniform exploration at rate eps finds a hidden
item worth G purchases a night; every explored slot costs d. Formula against a
simulation of the discovery night."""
import numpy as np
from scipy.optimize import brentq

N, S, c, d, G, T = 2_000, 20_000, 0.1, 0.01, 50.0, 60


def h(x):
    return (1 - (1 + x) * np.exp(-x)) / x ** 2


def value(eps):
    """Expected purchases gained over T nights, continuous discovery time."""
    lam = eps * S * c / N
    return G * (T - (1 - np.exp(-lam * T)) / lam) - eps * S * d * T


def simulated(eps, runs=200_000, seed=0):
    """Discovery on a whole night, with the exact chance per night."""
    p = 1 - (1 - eps * c / N) ** S
    found = np.random.default_rng(seed).geometric(p, runs)  # night of discovery, 1 on
    return np.mean(G * np.clip(T - found, 0, None)) - eps * S * d * T


print(f"chance of discovery a night at eps 0.05: {1 - (1 - 0.05 * c / N) ** S:.4f}, "
      f"lambda {0.05 * S * c / N:.4f}")
print(f"break-even horizon 2dN/(Gc): {2 * d * N / (G * c):.1f} nights")
x = brentq(lambda x: h(x) - d * N / (G * T * c), 1e-6, 50)
eps_star = x * N / (S * c * T)
print(f"h(x*) = dN/(GTc) = {d * N / (G * T * c):.4f}: x* = {x:.3f}, eps* = {eps_star:.4f}")
print("eps      formula   simulated")
for eps in (0.01, 0.03, eps_star, 0.1, 0.2):
    print(f"{eps:.4f} {value(eps):9.1f} {simulated(eps):11.1f}")
grid = np.linspace(0.001, 0.3, 3_000)
print(f"best eps on a grid of the formula: {grid[np.argmax(value(grid))]:.4f}")
for n_nights in (1, 60):
    n = S * n_nights
    print(f"IPS of the hidden item's click rate 0.1 from {n:,} logged slots at eps*: "
          f"sd {np.sqrt(0.1 * N / (eps_star * n)):.3f}")
