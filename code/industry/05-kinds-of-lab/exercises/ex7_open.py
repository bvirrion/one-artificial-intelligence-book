"""Exercise 7: the share of each year's models with downloadable weights, by kind of organisation."""
from collections import Counter

from common import step

k = step("s04_kinds.py")
p = step("s06_publish.py")
for y in [str(y) for y in range(2021, 2027)]:
    tot, opened = Counter(), Counter()
    for m in k["models"]:
        if m["date"].startswith(y):
            tot[k["kind"](m)] += 1
            opened[k["kind"](m)] += p["access"](m["accessibility"]) == "weights"
    print(f"{y}: " + "  ".join(f"{kd} {opened[kd]}/{tot[kd]}" for kd in ("industry", "academia", "both")))
