"""The back wall, 9 m away, is one flat colour: block matching there, against the
floor. The best matching cost says how sure the matcher is; the error says whether
it was right."""
import numpy as np
from rooms import camera, render, room
from stereo import disparity, grey

F, B = 140.0, 0.2
scene = room(3, speckle=True)
left, Z = render(scene, camera((160, 120), F), supersample=3)
right, _ = render(scene, camera((160, 120), F, dx=B), supersample=3)
d, cost = disparity(grey(left), grey(right), max_d=24)
cols = np.arange(160)[None, :]
regions = {"lower half": np.isfinite(cost) & (np.arange(120)[:, None] >= 60),
           "back wall": np.isfinite(cost) & (Z > 8.9) & (cols > 40) & (cols < 120)}
for name, m in regions.items():
    err = np.abs(d[m] - F * B / Z[m])
    found = np.median(F * B / np.maximum(d[m], 1e-6))
    print(f"{name:>10}: median best cost {max(np.median(cost[m]), 0.0):.4f};"
          f" {np.mean(err > 1):.0%} of {m.sum()} pixels off by more than 1")
    print(f"{'':>10}  median depth found {found:.1f} m, true {np.median(Z[m]):.1f} m")
