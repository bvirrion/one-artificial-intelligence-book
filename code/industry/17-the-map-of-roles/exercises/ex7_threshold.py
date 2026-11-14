"""Exercise 7: the map's verdicts depend on two thresholds. Count the books flagged off the
reading path, and on it but rarely named, as the thresholds move."""
from common import step

s = step("s07_matrix.py")
for wide, rare in [(0.15, 0.03), (0.25, 0.05), (0.35, 0.10)]:
    off = {f: [b for b in s["BOOKS"] if s["share"][f, b] >= wide and b not in s["reading"](f)]
           for f in s["FAMILY_PATHS"]}
    low = {f: [b for b in s["reading"](f) if b in s["BOOKS"] and s["share"][f, b] < rare]
           for f in s["FAMILY_PATHS"]}
    print(f"wide {wide:.0%}, rare {rare:.0%}: off the path {sum(map(len, off.values()))},",
          f"rare on it {sum(map(len, low.values()))}; res.eng off: {off['research engineer']},",
          f"infra rare: {low['infrastructure and systems']}")
