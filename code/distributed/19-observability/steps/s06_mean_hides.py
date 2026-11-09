"""Simulated: an emitter that stands in for 1,000 workers. Each reports its compute time per step, about 210 ms with
some noise; from step 50 on, worker 617 takes 900 ms. What do the mean, the median, the p99 and the max show?"""
import numpy as np

rng = np.random.default_rng(0)
WORKERS, SLOW = 1000, 617


def compute_times(step):
    t = rng.normal(210, 30, WORKERS).clip(150)  # a worker's own compute, ms
    if step >= 50:
        t[SLOW] = 900 + rng.normal(0, 10)
    return t


print("step    mean  median     p99     max  argmax   (the step lasts as long as the max)")
for step in (10, 20, 40, 49, 50, 51, 60, 80):
    t = compute_times(step)
    p50, p99 = np.percentile(t, [50, 99])
    print(f"{step:4d}  {t.mean():6.1f}  {p50:6.1f}  {p99:6.1f}  {t.max():6.1f}  {t.argmax():6d}")
