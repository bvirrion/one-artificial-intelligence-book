"""Chart data for chapter 13: the campaign's calendar (s02), the delay of each detector
on each fault (s08's table), and every set of the detectors quiet on the harmless change
with its false pages a week and its mean delay (s08)."""
import contextlib
import csv
import io
import itertools
import runpy
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "production-ml" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
with contextlib.redirect_stdout(io.StringIO()):
    S = runpy.run_path(str(HERE / "steps" / "s08_set.py"))
FAULTS, START, BUDGET, DELAY, FALSE = S["FAULTS"], S["START"], S["BUDGET"], S["DELAY"], S["FALSE"]
with (OUT / "calendar.csv").open("w", newline="") as f:
    out = csv.writer(f)
    out.writerow(["row", "fault", "where", "kind", "start", "end"])
    for i, (name, (where, _, _, days)) in enumerate(FAULTS.items()):
        end = START[name] + days if days else S["LAST"] + 1
        kind = ["world", "source", "serving"].index(where)
        out.writerow([len(FAULTS) - 1 - i, name.replace("_", " "), where, kind, START[name], end])
with (OUT / "delay.csv").open("w", newline="") as f:
    out = csv.writer(f)
    out.writerow(["x", "y", "delay", "label"])
    for j, name in enumerate(FAULTS):
        for i, k in enumerate(S["RULES"]):
            d = DELAY[name][k]
            out.writerow([i, len(FAULTS) - 1 - j, 40 if d is None else min(d, 40),
                          "-" if d is None else d])
HARMFUL = [f for f in FAULTS if BUDGET[f] is not None]
with (OUT / "sets.csv").open("w", newline="") as f:
    out = csv.writer(f)
    out.writerow(["false", "mean_delay", "in_budget", "chosen", "set"])
    quiet = S["quiet"]
    for r in range(1, len(quiet) + 1):
        for subset in itertools.combinations(quiet, r):
            delay = [min((DELAY[g][k] for k in subset if DELAY[g][k] is not None),
                         default=None) for g in HARMFUL]
            mean = np.mean([30 if d is None else min(d, 30) for d in delay])
            ok = sum(d is not None and d <= BUDGET[g]
                     for d, g in zip(delay, HARMFUL, strict=True))
            out.writerow([f"{sum(FALSE[k] for k in subset):.3f}", f"{mean:.2f}", ok,
                          int(set(subset) == set(S["chosen"])), "+".join(subset)])
