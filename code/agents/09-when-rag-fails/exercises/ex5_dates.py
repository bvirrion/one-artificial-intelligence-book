"""Exercise 5: the freshness rule of s06 when one source dates its passages wrongly: a tenth
of last month's passages carry this month's date. How many of the new mayors does it get?"""
import io
import random
import runpy
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

STEPS = Path(__file__).resolve().parents[1] / "steps"
sys.path.insert(0, str(STEPS))
with redirect_stdout(io.StringIO()):
    s06 = runpy.run_path(str(STEPS / "s06_dates.py"), run_name="exercise")
index, moved, now, WORLD = s06["index"], s06["moved"], s06["now"], s06["WORLD"]
rng = random.Random(55)
for c in index.chunks:
    if c.meta["date"] == "2026-10" and rng.random() < 0.1:
        c.meta["date"] = "2026-11"  # a source that stamps every page with today's date
ks = sorted(moved)
for rule, pick in (("all hits", lambda hits: hits), ("newest", s06["freshest"])):
    replies = s06["ask"]([now[k] for k in ks], pick)
    right = np.mean([r.text == now[k].value for r, k in zip(replies, ks, strict=True)])
    old = np.mean([r.text == WORLD[k].value for r, k in zip(replies, ks, strict=True)])
    print(f"{len(ks)} new mayors, {rule:8}: right today {right:.3f}, last month's {old:.3f}")
