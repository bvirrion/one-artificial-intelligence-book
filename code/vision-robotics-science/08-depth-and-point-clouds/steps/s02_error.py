"""Stereo depth error against distance in the lower half of the image (the speckled floor
and the objects on it): the median disparity error, the median depth error, and the depth
error the rule of chapter 7 predicts, Z^2 dd / (f b)."""
import numpy as np
from rooms import camera, render, room
from stereo import disparity, grey

F, B = 140.0, 0.2
scene = room(3, speckle=True)
left, Z = render(scene, camera((160, 120), F), supersample=3)
right, _ = render(scene, camera((160, 120), F, dx=B), supersample=3)
d, cost = disparity(grey(left), grey(right), max_d=24)
floor = np.isfinite(cost) & (np.arange(120)[:, None] >= 60)
dd = np.abs(d - F * B / Z)
dz = np.abs(F * B / np.maximum(d, 1e-6) - Z)
for lo, hi in ((1.5, 2.5), (2.5, 3.5), (3.5, 5), (5, 7), (7, 9.5)):
    m = floor & (Z >= lo) & (Z < hi)
    z = np.median(Z[m])
    rule = z ** 2 * np.median(dd[m]) / (F * B)
    print(f"{lo}-{hi} m ({m.sum():4d} pixels): disparity error {np.median(dd[m]):.2f},"
          f" depth error {np.median(dz[m]):.3f} m, rule {rule:.3f} m")
