"""Stage 6: failures that are not memoryless. Weibull lifetimes of shape 0.7 and the same mean: a new machine fails
early more often than an old one, and every failed machine is replaced by a new one. The best interval against
Young's, at two cluster sizes, 100 runs a point; the job starts on a cluster of new machines."""
import math

from s05_formula import MEAN
from s06_young import SAVE, measured

print("    n  lifetimes     Young T*  its overhead   best T of the sweep  overhead")
for n in (124, 1000):
    young = math.sqrt(2 * SAVE * MEAN / n)
    for name, shape in (("exponential", 1.0), ("Weibull 0.7", 0.7)):
        sweep = {f: measured(n, young * f, shape=shape) for f in (0.5, 0.7, 0.85, 1.0, 1.2, 1.5)}
        f = min(sweep, key=sweep.get)
        print(f"{n:5}  {name:12} {young:8.3f} {sweep[1.0]:12.3f} {young * f:20.3f} {sweep[f]:9.3f}")
