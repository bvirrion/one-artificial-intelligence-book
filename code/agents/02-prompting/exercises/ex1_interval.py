"""Exercise 1: the interval of s01 by hand, and why first_letter's upper end passes 1."""
from lab.evalstats import mean_ci, z_for

Z = z_for(0.95)


def by_hand(k, n, z=Z):
    p = k / n
    half = z * (p * (1 - p) / n) ** 0.5
    return p, p - half, p + half


if __name__ == "__main__":
    for k, n in ((354, 480), (79, 80)):
        p, lo, hi = by_hand(k, n)
        x = [1] * k + [0] * (n - k)
        print(f"{k}/{n}: by hand {p:.3f} [{lo:.3f}, {hi:.3f}]; normal {mean_ci(x).fmt()}; "
              f"Wilson {mean_ci(x, method='wilson').fmt()}")
