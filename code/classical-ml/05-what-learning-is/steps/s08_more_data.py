import numpy as np
from s06_validation import mse, sample

rng = np.random.default_rng(3)
x_new, y_new = sample(1000, rng)
print("degree 9, 100 datasets at each size, medians")
print("    n  training  new points")
for n in (10, 12, 20, 50, 100, 1000):
    train, test = [], []
    for _ in range(100):
        x, y = sample(n, rng)
        fit = np.polyfit(x, y, 9)
        train.append(mse(fit, x, y))
        test.append(mse(fit, x_new, y_new))
    print(f"{n:5d} {np.median(train):9.4f} {np.median(test):11.4f}")
