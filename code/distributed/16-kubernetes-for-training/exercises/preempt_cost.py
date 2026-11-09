"""Exercise 7: the work a preemption costs a gang, against the save interval and whether a save fits the grace."""
import numpy as np

rng = np.random.default_rng(0)
PODS, RESTART = 64, 300  # pods of the gang; seconds to start it again (the queue not counted)
print(f"a gang of {PODS} pods; a preemption at a uniform random time; {RESTART} s to start again")
print(f"{'save every':>11} {'save fits grace':>16} {'lost pod-hours':>15}")
for every in (600, 1800, 3600):
    since = rng.uniform(0, every, 100_000)  # seconds since the last save, when the preemption comes
    for fits in (False, True):
        lost = (RESTART + (0 * since if fits else since)) * PODS / 3600
        print(f"{every:>10}s {str(fits):>16} {lost.mean():>15.1f}")
