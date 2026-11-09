"""Exercise 23.2: the classical bound on the error of a float32 sum, n terms added one at a time, against the errors
step 4 printed. With k lanes, each lane adds n/k terms and the k lane sums are added after, so a term goes through
at most n/k - 1 + k - 1 additions."""
import numpy as np

u = 2.0**-24  # float32's unit roundoff
i = np.arange(4096)
p = (np.float32(0.001) * (i % 97).astype(np.float32)) * (np.float32(0.002) * (i % 89).astype(np.float32))
size = sum(abs(float(v)) for v in p)  # the sum of the magnitudes; here every term is >= 0
exact = sum(float(v) for v in p)


def in_order(values):
    total = np.float32(0)
    for v in values:
        total = np.float32(total + v)
    return float(total)


def gamma(k):
    return k * u / (1 - k * u)


for name, k in (("left to right", 1), ("8 lanes", 8), ("16 lanes", 16), ("64 lanes", 64)):
    got = in_order([in_order(p[j::k]) for j in range(k)]) if k > 1 else in_order(p)
    adds = 4096 // k - 1 + k - 1
    print(f"{name:14} at most {adds:4} additions a term, bound {gamma(adds) * size:.2e}, "
          f"error {abs(got - exact):.2e}")
