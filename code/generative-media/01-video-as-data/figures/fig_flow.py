"""Chart data: Lucas-Kanade flow of single pixels of the square, by kind of window (s10)."""
import contextlib
import importlib.util
import io
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "generative-media" / HERE.name

spec = importlib.util.spec_from_file_location("s10", HERE / "steps" / "s10_aperture.py")
m = importlib.util.module_from_spec(spec)
with contextlib.redirect_stdout(io.StringIO()):
    spec.loader.exec_module(m)
OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(0)
with open(OUT / "flow.csv", "w", encoding="utf8") as f:
    f.write("u,v,kind\n")
    for kind, name in enumerate(("corners", "vertical edges", "horizontal edges")):
        points = np.concatenate(m.sums[name])
        for u, v in points[rng.permutation(len(points))[:150]]:
            f.write(f"{u:.3f},{v:.3f},{kind}\n")
with open(OUT / "flow_true.csv", "w", encoding="utf8") as f:
    f.write("u,v\n")
    f.write(f"{m.dx:.3f},{m.dy:.3f}\n")
