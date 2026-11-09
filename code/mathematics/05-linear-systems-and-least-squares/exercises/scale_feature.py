"""Exercise 5: measure a feature in smaller units. What changes in the fit?"""
import numpy as np

rng = np.random.default_rng(0)
x = rng.uniform(0, 10, size=50)
y = 2.0 + 0.7 * x + rng.normal(size=50)
A = np.column_stack([np.ones(50), x])
B = np.column_stack([np.ones(50), 1000 * x])
wa = np.linalg.lstsq(A, y, rcond=None)[0]
wb = np.linalg.lstsq(B, y, rcond=None)[0]
print("coefficients:", wa.round(6), wb.round(9))
print("largest gap between the fits:", np.abs(A @ wa - B @ wb).max())
print("condition of A.T A:", f"{np.linalg.cond(A.T @ A):.3g}", " of B.T B:", f"{np.linalg.cond(B.T @ B):.3g}")
