import numpy as np
from s06_validation import mse, sample

rng = np.random.default_rng(1)
x, y = sample(30, rng)
for degree in (15, 20, 25, 29):
    naive = np.polyfit(x, y, degree)
    print(f"degree {degree}: training error {mse(naive, x, y):.4f}")
