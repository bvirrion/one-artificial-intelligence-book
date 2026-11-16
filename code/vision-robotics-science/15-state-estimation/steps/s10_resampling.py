"""Degeneracy: the filter of s09 with 1,000 particles, without and with resampling, over
20 drives. The effective sample size, 1 / sum(w^2), counts the particles still carrying
the weight; coverage: the truth inside the particles' 95 % interval, from 6 s on."""
import numpy as np
from s09_particles import corridor, particle_filter

for resample in (False, True):
    ess, errors, covered = [], [], []
    for seed in range(20):
        x, odometry, ranges = corridor(seed)
        history = particle_filter(odometry, ranges, 1000, seed=seed, resample=resample)
        ess.append([1 / np.sum(w**2) for _, w in (history[0], history[49], history[-1])])
        for k in range(60, 150):
            p, w = history[k]
            mean = p @ w
            errors.append(mean - x[k])
            covered.append(abs(mean - x[k]) <= 1.96 * np.sqrt(((p - mean) ** 2) @ w))
    a, b, c = np.median(ess, axis=0)
    print(f"resampling {'on ' if resample else 'off'}: median effective sample size "
          f"{a:5.1f} at 0.1 s, {b:5.1f} at 5 s, {c:5.1f} at 15 s")
    print(f"               rms error {np.sqrt(np.mean(np.square(errors))):.3f} m; "
          f"95 % intervals cover {np.mean(covered):.1%}")
