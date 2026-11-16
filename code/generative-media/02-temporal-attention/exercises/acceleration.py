"""Exercise 6: the track error of a point that accelerates, by the test and by the formula."""
import math

import torch
from lab.videogen import track_error

F = 8
f = torch.arange(F, dtype=torch.float32)
for a in (0.0, 0.1, 0.2):
    x = 2.0 + 0.5 * f + 0.5 * a * f ** 2  # centre in pixels: constant acceleration a
    frames = torch.full((1, F, 3, 8, 64), -1.0)
    for k in range(F):  # two pixels weighted so that their centroid is exactly x
        i, frac = int(x[k]), float(x[k] - int(x[k]))
        frames[0, k, :, 4, i] = 2 * (1 - frac) - 1
        frames[0, k, :, 4, i + 1] = 2 * frac - 1
    print(f"a={a:.1f} px/frame^2: track error {track_error(frames, threshold=-1.0).item():.3f}, "
          f"formula (a/2) sqrt(21) = {a / 2 * math.sqrt(21):.3f}")
