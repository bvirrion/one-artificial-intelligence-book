"""Exercise 8: on a hard polynomial basis, the normal equations lose twice the digits."""
import numpy as np

x = np.linspace(0, 1, 60)
print(f"{'degree':>6}{'cond(V)':>12}{'normal':>12}{'lstsq':>12}")
for degree in (3, 5, 7, 9, 11, 13):
    V = np.vander(x, degree + 1, increasing=True)
    truth = np.ones(degree + 1)
    y = V @ truth
    by_normal = np.linalg.solve(V.T @ V, V.T @ y)
    by_lstsq = np.linalg.lstsq(V, y, rcond=None)[0]
    print(f"{degree:>6}{np.linalg.cond(V):>12.2e}"
          f"{np.abs(by_normal - truth).max():>12.2e}{np.abs(by_lstsq - truth).max():>12.2e}")
