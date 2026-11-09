"""Exercise 2: the cluster's mean time between failures M = m / n, Young's interval sqrt(2 C M) and the exact
overhead there, for m = 1,700 hours, C = 10 minutes and R = 20 minutes."""
import math

from lab.clustersim import exact_overhead

m, save, restart = 1700.0, 1 / 6, 1 / 3
for n in (124, 1000, 10_000):
    mtbf = m / n
    young = math.sqrt(2 * save * mtbf)
    print(f"{n:6} machines: M = {mtbf:6.3f} h, Young T* = {young:5.3f} h ({60 * young:4.1f} min), "
          f"overhead {exact_overhead(young, save, mtbf, restart):.3f}")
