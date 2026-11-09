import numpy as np
from s05_noise import condition, rbf

if __name__ == "__main__":
    x = np.linspace(0, 10, 40)
    grid = np.linspace(0, 10, 997)
    K = rbf(x, x) + 1e-10 * np.eye(40)
    print(f"40 exact values of sin(x); condition number of K {np.linalg.cond(K):.1e}")
    K_s = rbf(x, grid)
    var_inv = 1 - np.einsum("ij,ik,kj->j", K_s, np.linalg.inv(K), K_s)  # the textbook formula, as written
    _, cov = condition(x, np.sin(x), grid, rbf)
    var_chol = np.diag(cov)
    for name, var in (("explicit inverse", var_inv), ("Cholesky", var_chol)):
        print(f"{name:16s}: {np.sum(var < 0):3d} of 997 variances below zero, smallest {var.min():.1e};"
              f" sd is NaN at {np.sum(np.isnan(np.sqrt(np.where(var < 0, np.nan, var))))}")
