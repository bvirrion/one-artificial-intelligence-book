"""Exercise 5: the window of block matching, 3, 7 and 15 pixels: the share of pixels off by
more than one pixel on the floor (lower half) and on the back wall, room 3."""
import _load  # noqa: F401
import numpy as np
from rooms import camera, render, room
from stereo import disparity, grey

F, B = 140.0, 0.2
scene = room(3, speckle=True)
left, Z = render(scene, camera((160, 120), F), supersample=3)
right, _ = render(scene, camera((160, 120), F, dx=B), supersample=3)
cols = np.arange(160)[None, :]
for w in (3, 7, 15):
    d, cost = disparity(grey(left), grey(right), max_d=24, window=w)
    regions = {"lower half": np.isfinite(cost) & (np.arange(120)[:, None] >= 60),
               "back wall": np.isfinite(cost) & (Z > 8.9) & (cols > 40) & (cols < 120)}
    off = {k: np.mean(np.abs(d[m] - F * B / Z[m]) > 1) for k, m in regions.items()}
    print(f"window {w:2d}: off by more than 1 pixel, lower half {off['lower half']:.0%},"
          f" back wall {off['back wall']:.0%}")
