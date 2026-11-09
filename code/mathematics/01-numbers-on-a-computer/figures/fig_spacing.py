"""Chart data: the gap between neighbouring floats at each power of two, from np.spacing."""
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "mathematics" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)

with open(OUT / "spacing.csv", "w", encoding="utf8") as f:
    f.write("x,float32,float64\n")
    for j in range(-20, 61):
        x = 2.0**j
        f.write(f"{x:.6e},{float(np.spacing(np.float32(x))):.6e},{float(np.spacing(x)):.6e}\n")
