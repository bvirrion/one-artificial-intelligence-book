import numpy as np

MEAN = np.array([1.0, -1.0])


def cavi(rho, sweeps=2000, tol=1e-10, start=(5.0, 5.0)):
    """Mean-field q(z1) q(z2) for N(MEAN, [[1, rho], [rho, 1]]), one factor at a time."""
    L = np.linalg.inv(np.array([[1.0, rho], [rho, 1.0]]))  # the precision matrix
    m = np.array(start)
    for sweep in range(1, sweeps + 1):
        old = m.copy()
        m[0] = MEAN[0] - L[0, 1] / L[0, 0] * (m[1] - MEAN[1])  # the best q(z1) given q(z2): a Gaussian
        m[1] = MEAN[1] - L[1, 0] / L[1, 1] * (m[0] - MEAN[0])
        if np.abs(m - old).max() < tol:
            return m, 1 / np.diag(L), sweep  # each factor's variance is 1 / L_jj, whatever the means do
    return m, 1 / np.diag(L), sweeps


if __name__ == "__main__":
    for rho in (0.5, 0.9, 0.99):
        m, var, sweeps = cavi(rho)
        kl = -0.5 * np.log(1 - rho**2)  # KL(q || p) at the optimum
        print(f"rho {rho:4.2f}: means {np.round(m, 6)} after {sweeps:4d} sweeps; variances {np.round(var, 4)}"
              f" against 1; 1 - rho^2 = {1 - rho**2:.4f}; KL {kl:.3f}")
