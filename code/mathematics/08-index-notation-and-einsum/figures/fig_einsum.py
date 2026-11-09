"""Data for the chapter's charts: operations per plan, and the crop with its patches."""
from pathlib import Path

import numpy as np
from sklearn.datasets import load_sample_image

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "mathematics" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)

(OUT / "plans.csv").write_text(
    "plan,mult\n" f"0,{10 * 100 * 5 + 10 * 5 * 50}\n" f"1,{100 * 5 * 50 + 10 * 100 * 50}\n" f"2,{10 * 100 * 5 * 50}\n"
)

crop = load_sample_image("china.jpg").mean(axis=2)[150:214, 200:264]
with open(OUT / "crop.csv", "w") as f:
    f.write("x,y,v\n")
    for row in range(64):
        for col in range(64):
            f.write(f"{col},{row},{crop[row, col]:.1f}\n")
GAP = 2
side = 64 + 3 * GAP
grid = np.full((side, side), 300.0)
for r in range(4):
    for c in range(4):
        top, left = r * (16 + GAP), c * (16 + GAP)
        grid[top:top + 16, left:left + 16] = crop[r * 16:r * 16 + 16, c * 16:c * 16 + 16]
with open(OUT / "patches.csv", "w") as f:
    f.write("x,y,v\n")
    for row in range(side):
        for col in range(side):
            f.write(f"{col},{row},{grid[row, col]:.1f}\n")
