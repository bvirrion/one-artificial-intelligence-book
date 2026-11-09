"""Which axes unbroadcast sums for each pair of shapes."""
import contextlib
import io
import runpy
from pathlib import Path

import numpy as np

with contextlib.redirect_stdout(io.StringIO()):
    ns = runpy.run_path(str(Path(__file__).resolve().parents[1] / "steps" / "s16_unbroadcast.py"), run_name="exercise")
unbroadcast = ns["unbroadcast"]
for s, t in (((2, 1, 3), (4, 1)), ((5,), ()), ((3, 1), (1, 4))):
    out = np.broadcast_shapes(s, t)
    g = np.ones(out)
    a, b = unbroadcast(g, s), unbroadcast(g, t)
    print(f"{s} + {t} -> {out}: first gets {a.shape} of {a.ravel()[0]:.0f}s, second {b.shape} of {b.ravel()[0]:.0f}s")
