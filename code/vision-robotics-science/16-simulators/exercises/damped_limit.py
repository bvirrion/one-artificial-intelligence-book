"""Exercise 7: the largest stable step of semi-implicit Euler on the contact spring of s09
(k = 10,000 N/m, 1 kg), with and without its damper: the spectral radius of the one-step
matrix, scanned in steps of 0.01 ms."""
import numpy as np

K = 1e4


def radius(h, c, m=1.0):
    a = np.array([[1 - h * c / m, -h * K / m], [h * (1 - h * c / m), 1 - h * h * K / m]])
    return np.abs(np.linalg.eigvals(a)).max()


for c in (0.0, 20.0, 100.0):
    steps = np.arange(1e-5, 3e-2, 1e-5)
    stable = steps[[radius(h, c) <= 1 + 1e-12 for h in steps]]
    formula = (-2 * c + np.sqrt(4 * c * c + 16 * K)) / (2 * K)
    print(f"c = {c:5.1f} N s/m: stable up to {stable.max() * 1000:.2f} ms "
          f"(h^2 k + 2 h c < 4 m gives {formula * 1000:.2f} ms)")
