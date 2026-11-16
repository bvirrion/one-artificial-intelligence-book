"""Figure data for chapter 15: the errors over one drive (s01-s03), coverage and NIS against
the process-noise setting (s05), and the particles in the corridor at four times (s09)."""
import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from s01_sensors import drive  # noqa: E402
from s03_kalman import kalman  # noqa: E402
from s05_consistency import audit  # noqa: E402
from s09_particles import corridor, particle_filter  # noqa: E402

OUT = HERE.parents[2] / "figdata/vision-robotics-science" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)


def write(name, header, rows):
    with open(OUT / name, "w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


x, odometry, readings = drive(0)
dead = np.cumsum(odometry * 0.1)
means, variances = kalman(odometry, readings)
write("drive.csv", ["t", "dead", "reading", "kalman", "band"],
      [[f"{(k + 1) * 0.1:.1f}", f"{dead[k] - x[k]:.4f}", f"{readings[k] - x[k]:.4f}",
        f"{means[k] - x[k]:.4f}", f"{1.96 * np.sqrt(variances[k]):.4f}"] for k in range(len(x))])
rows = []
for scale in np.logspace(-2, 2, 9):
    cover, mean_nis, high, error = audit(scale)
    rows.append([f"{scale:.4g}", f"{cover:.4f}", f"{mean_nis:.4f}", f"{high:.4f}", f"{error:.4f}"])
write("coverage.csv", ["scale", "cover", "nis", "high", "rms"], rows)
x, odometry, ranges = corridor(0)
history = particle_filter(odometry, ranges, 1000)
edges = np.linspace(0, 20, 81)
rows = []
for k in (0, 49, 59, 149):
    p, w = history[k]
    weight, _ = np.histogram(p, bins=edges, weights=w)
    rows += [[f"{(k + 1) * 0.1:.1f}", f"{(a + b) / 2:.3f}", f"{v:.5f}"]
             for a, b, v in zip(edges[:-1], edges[1:], weight, strict=True)]
write("particles.csv", ["t", "x", "weight"], rows)
