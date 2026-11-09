"""Exercise 4: the error of a mean of N estimates is bias^2 + variance / N. Which lambda wins for each N?"""
import numpy as np

lams = np.array([0.0, 0.5, 0.8, 0.9, 0.95, 1.0])
bias2 = np.array([0.0932, 0.0168, 0.0021, 0.0005, 0.0001, 0.0])  # s03's printed rows
var = np.array([1.878, 1.734, 3.368, 5.101, 6.877, 10.602])
for n in (1, 10, 100, 256, 1000, 10000):
    mse = bias2 + var / n
    print(f"N = {n:5d}: best lambda {lams[mse.argmin()]:.2f}, error " + " ".join(f"{x:.4f}" for x in mse))
