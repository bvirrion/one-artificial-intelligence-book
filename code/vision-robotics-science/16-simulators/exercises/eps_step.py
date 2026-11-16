"""Exercise 4: the smoothed friction law is a stiff system of its own. The block of s04
pushed at 1 m/s, for three smoothing widths eps and five time steps: the slide distance
(Coulomb's law gives 17.0 cm) and whether the speed still changes sign at the end."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s01_drop import G  # noqa: E402
from s04_friction import MU, slide  # noqa: E402

for eps in (0.001, 0.01, 0.1):
    limit = 2 * eps / (MU * G)
    cells = []
    for dt in (1e-3, 5e-3, 1e-2, 2e-2, 4e-2):
        xs = slide(1.0, eps=eps, dt=dt, seconds=4.0)
        v = np.diff(xs[-20:]) / dt
        flips = (np.sign(v[1:]) != np.sign(v[:-1])).any()
        cells.append(f"{xs[-1] * 100:5.1f}{'*' if flips else ' '}")
    print(f"eps {eps:5.3f} (stable below {limit * 1000:5.2f} ms): " + " ".join(cells))
print("columns: 1, 5, 10, 20, 40 ms; * the speed still flips sign over the last 20 steps")
