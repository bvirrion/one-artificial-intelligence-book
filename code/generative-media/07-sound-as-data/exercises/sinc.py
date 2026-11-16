"""Exercise 8: the 440 Hz tone rebuilt between its 16 kHz samples by the sampling theorem's sum of
sincs, truncated to K samples on each side: the largest error at 1,000 points in the middle."""
import numpy as np

sr, f = 16000, 440.0
n = np.arange(sr)
x = np.sin(2 * np.pi * f * n / sr)
rng = np.random.default_rng(0)
times = 7000 + rng.random(1000) * 2000  # in samples, between two sample instants
truth = np.sin(2 * np.pi * f * times / sr)
for k in (4, 16, 64, 256, 1024):
    est = np.array([np.dot(x[int(t) - k:int(t) + k + 1],
                           np.sinc(t - np.arange(int(t) - k, int(t) + k + 1))) for t in times])
    print(f"K = {k:5d}: largest error {np.abs(est - truth).max():.2e}")
