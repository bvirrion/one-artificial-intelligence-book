"""Stage 4, the first acceptance test: lab.clustersim, the simulator of stages 1 to 3 made a module, against chapter
14's exact overhead (M + R)(exp((T + C) / M) - 1) / T - 1, at eight settings, 200 runs each."""
import math
import statistics

from lab.clustersim import Job, Machines, exact_overhead, fixed, simulate

MEAN = 1700.0  # hours between failures of one machine (assumed)
SETTINGS = [  # (machines, period T, save C, restart R), hours
    (124, 2.0, 1 / 6, 0.0), (124, 2.0, 1 / 6, 1 / 3), (124, 8.0, 1 / 6, 1 / 3), (124, 2.0, 1.0, 1 / 3),
    (1000, 0.5, 1 / 6, 0.0), (1000, 0.5, 1 / 6, 1 / 3), (1000, 2.0, 1 / 6, 1 / 3), (1000, 0.5, 1 / 60, 1 / 3),
]
if __name__ == "__main__":
    print("    n      T      C      R   simulated (s.e.)    formula      z")
    for n, period, save, restart in SETTINGS:
        runs = [simulate(Machines(n, MEAN), Job(400.0, save, restart), fixed(period), seed=s).overhead
                for s in range(200)]
        mean, se = statistics.mean(runs), statistics.stdev(runs) / math.sqrt(len(runs))
        exact = exact_overhead(period, save, MEAN / n, restart)
        print(f"{n:5} {period:6.2f} {save:6.3f} {restart:6.3f}   {mean:8.4f} ({se:.4f})   {exact:8.4f}"
              f"  {(mean - exact) / se:+5.2f}")
