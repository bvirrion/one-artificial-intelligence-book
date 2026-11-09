import numpy as np
from s02_laplace import make_data
from s03_metropolis import metropolis


def ess(chain):
    """Effective sample size n / tau, with tau = -1 + 2 * (sum of pairs of autocorrelations, while positive)."""
    z = chain - chain.mean()
    n = len(z)
    acf = np.correlate(z, z, "full")[n - 1:] / (z @ z)
    tau = -1.0
    for k in range(0, n - 1, 2):
        pair = acf[k] + acf[k + 1]  # Geyer's initial positive sequence: lags 2k and 2k + 1
        if pair <= 0:
            break
        tau += 2 * pair
    return n / tau


if __name__ == "__main__":
    x, y = make_data()
    for step in (0.2, 1.0, 2.5, 6.0):
        chain, rate = metropolis(x, y, step=step)
        print(f"step {step:3.1f}: acceptance {rate:.3f}, effective sample size of the slope"
              f" {ess(chain[1000:, 1]):6.0f} of 19000")
