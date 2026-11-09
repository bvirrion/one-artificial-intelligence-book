"""Exercise 8: synchronous steps that wait for all n workers, or for the first n of n + b (backup workers), when
step times are random. A model, not a measurement: lognormal times, and one in fifty of a worker's steps 5x slow."""
import numpy as np

rng = np.random.default_rng(0)
STEPS, N = 100_000, 16
for b in (0, 1, 2, 4):
    times = rng.lognormal(mean=0.0, sigma=0.2, size=(STEPS, N + b))
    times *= np.where(rng.random((STEPS, N + b)) < 0.02, 5.0, 1.0)  # a straggling worker now and then
    step = np.sort(times, axis=1)[:, N - 1]  # the n-th arrival ends the step
    print(f"n = {N}, b = {b}: mean step {step.mean():.3f} (one worker's mean {times.mean():.3f}), "
          f"gradients per unit time per machine {N / step.mean() / (N + b):.3f}")
