import numpy as np
from s05_predictive import NOISE, PRIOR_SD, make_data
from scipy.linalg import cho_factor, cho_solve

if __name__ == "__main__":
    x, y = make_data(50, high=10.0)
    Phi = x[:, None] ** np.arange(9)  # powers 0 to 8 of x on [0, 10]: columns from 1 to 100 million
    A = np.eye(9) / PRIOR_SD**2 + Phi.T @ Phi / NOISE**2  # the posterior precision
    b = Phi.T @ y / NOISE**2
    print(f"condition number of the precision: {np.linalg.cond(A):.1e}")
    for name, mean in (("explicit inverse", np.linalg.inv(A) @ b), ("Cholesky solve", cho_solve(cho_factor(A), b))):
        print(f"{name:16s}: relative residual |A m - b| / |b| = {np.linalg.norm(A @ mean - b) / np.linalg.norm(b):.1e}")
