"""Weekend problem: a printed sample-complexity bound read as a budget for a warehouse MDP, and the horizon cost under
the bounds and as measured."""
import numpy as np
from _load import load

S, A, delta, eps = 200, 4, 0.05, 0.1


def minimax(gamma, eps, c=1.0):
    """Corollary 2.7's total count of generative-model samples, with its unknown constant c set to c."""
    return c * S * A * np.log(c * S * A / delta) / ((1 - gamma) ** 3 * eps**2)


def crude(gamma, eps):
    """Samples per pair for Proposition 2.4's crude bound to reach eps, times the number of pairs."""
    return S * A * 2 * np.log(2 * S * A / delta) * gamma**2 / ((1 - gamma) ** 4 * eps**2)


for gamma in (0.95, 0.975):
    print(f"gamma {gamma}: minimax count with c = 1 {minimax(gamma, eps):.3g} "
          f"({minimax(gamma, eps) / (S * A):.3g} per pair); crude {crude(gamma, eps):.3g}")
print(f"doubling the horizon, 20 to 40: minimax x {minimax(0.975, eps) / minimax(0.95, eps):.2f}; crude x "
      f"{crude(0.975, eps) / crude(0.95, eps):.2f}; measured exponent 0.90 gives x {2 ** (2 * 0.90):.2f}")
print(f"with eps scaled to the horizon (eps = 0.1 x horizon / 20): minimax x "
      f"{minimax(0.975, 2 * eps) / minimax(0.95, eps):.2f}")
ns = load("s04_horizon.py")
P, R = ns["random_mdp"]()


def mean_error(gamma, N):
    return ns["plugin_errors"](P, R, gamma, N, seeds=400, rng=np.random.default_rng(7)).mean()


target = mean_error(0.95, 1000)
print(f"5-state MDP: mean error at gamma 0.95, N = 1,000: {target:.4f}")
for N in (1000, 2000, 3000, 3500, 4000, 5000):
    print(f"  gamma 0.975, N = {N:,}: {mean_error(0.975, N):.4f}")
