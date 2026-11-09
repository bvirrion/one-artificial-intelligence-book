"""Stage 2: an easy problem first. 1,000 rows, an intercept and four well-scaled features."""
import numpy as np
from s01_fitters import digits, fit_normal, fit_svd
from s02_sgd import fit_sgd

rng = np.random.default_rng(3)
x = np.column_stack([np.ones(1_000), rng.normal(size=(1_000, 4))])
y = x @ np.array([1.0, -2.0, 0.5, 3.0, -1.0]) + 0.1 * rng.normal(size=1_000)
reference = np.linalg.lstsq(x, y, rcond=None)[0]
print(f"condition number {np.linalg.cond(x):.2f}")
for name, b in (("normal", fit_normal(x, y)), ("svd", fit_svd(x, y)),
                ("sgd", fit_sgd(x, y, rate=0.01, epochs=50, batch=50))):
    print(f"{name:>6}: {np.round(b, 6)}   digits against np.linalg.lstsq {digits(b, reference):5.2f}")
