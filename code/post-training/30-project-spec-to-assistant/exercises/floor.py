"""Exercise 6: each family's change from the run on wider data to version 1, against the floor of two seeds.

    python exercises/floor.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))

from project import run  # noqa: E402

a, b, v1 = (run(name)["suite"]["by_family"] for name in ("sft-wide", "sft-wide-s2", "rlvr"))
print("family        seed 1  seed 2   floor  version 1  change  beyond the floor")
for f in a:
    floor, change = abs(a[f] - b[f]), v1[f] - a[f]
    beyond = "yes" if abs(change) > floor else "no"
    print(f"{f:<13}{a[f]:>7.2f}{b[f]:>8.2f}{floor:>8.2f}{v1[f]:>11.2f}{change:>+8.2f}  {beyond}")
