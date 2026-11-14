"""Exercise 7: every half-year from 2023 to 2027, how many compute provisions applied, and how
many of Epoch AI's models were above at least one applying number (conditions as in s04)."""
from datetime import date

from common import step

s = step("s04_conditions.py")
print("date        applying  models above one   above one, biology clause aside")
for year in range(2023, 2028):
    for month in (6, 12):
        when = date(year, month, 30 if month == 6 else 31)
        live = [t for t in s["load"]("thresholds.csv") if s["in_effect"](t, when)]
        hit, hit_main = set(), set()
        for t in live:
            for m in s["models"]:
                if date.fromisoformat(m["date"]) > when:
                    continue
                if s["OPS"][t["op"]](float(m["compute"]), float(t["flop"])):
                    if "biological" in t["other"]:
                        if m["domain"] == "Biology":
                            hit.add(m["model"])
                        continue
                    hit.add(m["model"])
                    hit_main.add(m["model"])
        print(f"{when}  {len(live):8d}  {len(hit):16d}   {len(hit_main):d}")
