"""Exercise 9: Gibbs sampling on the correlated Gaussian of s07; the lag-one autocorrelation is rho^2."""
import numpy as np


def gibbs(rho, n=20000, seed=0):
    rng = np.random.default_rng(seed)
    z, out = np.zeros(2), np.empty((n, 2))
    sd = np.sqrt(1 - rho**2)
    for t in range(n):
        z[0] = rho * z[1] + sd * rng.normal()  # z1 given z2 is N(rho z2, 1 - rho^2)
        z[1] = rho * z[0] + sd * rng.normal()
        out[t] = z
    return out


def main():
    out = {}
    for rho in (0.5, 0.9, 0.99):
        z = gibbs(rho)[:, 0]
        c = z - z.mean()
        lag1 = (c[1:] @ c[:-1]) / (c @ c)
        out[rho] = (round(lag1, 3), round(rho**2, 4), round(z.var(), 3), round((1 - rho**2) / (1 + rho**2) * len(z)))
    return out


if __name__ == "__main__":
    print(main())
