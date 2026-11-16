"""A grid of lines seen through barrel distortion, and the same grid corrected (CSV, NaN-separated)."""
from pathlib import Path

import numpy as np
from lab.camera import distort

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata/vision-robotics-science" / HERE.name
K = (-0.2, 0.05)
F, C = 56.0, 32.0
EDGE = 32 / 56

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    s = np.linspace(-EDGE, EDGE, 81)
    for c in np.linspace(-EDGE, EDGE, 9):
        for line in (np.stack([s, np.full_like(s, c)], 1), np.stack([np.full_like(s, c), s], 1)):
            d = distort(line, K)
            rows += [(*(F * line[i] + C), *(F * d[i] + C)) for i in range(len(s))]
            rows.append((np.nan,) * 4)
    with open(OUT / "grid.csv", "w", encoding="utf8") as f:
        f.write("u,v,ud,vd\n")
        f.writelines(",".join("nan" if np.isnan(x) else f"{x:.3f}" for x in r) + "\n" for r in rows)
