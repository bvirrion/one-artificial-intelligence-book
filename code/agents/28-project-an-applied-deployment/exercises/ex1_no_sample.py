"""Exercise 1: the system built from the customer's answers alone, ids as SH-12345 (version
1), against version 2, built after reading a sample, on the shadow pilot's week."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from criteria import evaluate, judge  # noqa: E402
from traffic import week  # noqa: E402

shadow = [m[1:] for m in week(1)]
for version in (1, 2):
    for name, _, _, n, iv, word in judge(evaluate(shadow, version)):
        print(f"version {version}: {name:13} n {n:4}  {iv.fmt():22} {word}")
