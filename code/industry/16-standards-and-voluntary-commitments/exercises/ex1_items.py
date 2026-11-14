"""Exercise 1: item by item, how many of the six cards report results, and how many are silent
or say the evaluation was not run."""
from collections import Counter

from common import step

s = step("s03_content.py")
for i in s["ITEMS"]:
    n = Counter(s["cell"][c, i]["state"] for c in s["cards"])
    print(f"{i:10} results {n['R']}  described {n['D']}  not run {n['N']}  absent {n['A']}")
