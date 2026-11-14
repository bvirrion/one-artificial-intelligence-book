"""Exercise 2: eval suites of 400 to 3,200 labelled messages, 100 draws of each size from four
weeks: how often each of version 2's criteria is decided, met or missed, not open."""
import random
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from criteria import AGREED, evaluate, judge  # noqa: E402
from traffic import week  # noqa: E402

graded = evaluate([m[1:] for w in range(4) for m in week(w)], 2).records  # every reply, once
rng = random.Random(0)
for size in (400, 800, 1600, 3200):
    decided = dict.fromkeys(AGREED, 0)
    for _ in range(100):
        for row in judge(SimpleNamespace(records=rng.sample(graded, size))):
            decided[row[0]] += row[5] != "open"
    print(f"{size:4} messages: decided " + ", ".join(f"{k} {v / 100:.2f}"
                                                     for k, v in decided.items()))
