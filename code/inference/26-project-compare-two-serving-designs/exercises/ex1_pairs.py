"""Exercise 1: how many pairs a tighter interval costs, from the spread of s08's pairs."""
import json

import numpy as np
from common import step

D = step("s04_design_b")
pairs = json.loads((D["SAVE"] / "s08_paired.json").read_text())
for metric in ("goodput", "compute"):
    diffs = np.array([p["B"][metric] / p["A"][metric] - 1 for p in pairs])
    sd = diffs.std(ddof=1)
    print(f"{metric}: {len(diffs)} pairs, mean {diffs.mean():+.1%}, sd of a pair's difference {sd:.1%}")
    for half in (0.05, 0.02, 0.01):
        n = int(np.ceil((1.96 * sd / half) ** 2))
        minutes = n * 2 * (D["T"]["SECONDS"] + 2) / 60
        m = round(minutes)
        print(f"  half-width {half:.0%}: about {n} pair{'s' * (n != 1)}, {m} minute{'s' * (m != 1)} of replay")
