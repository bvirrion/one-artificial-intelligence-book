"""Exercise 5: the records of s06 when closed means available to use (API, hosted or limited
access), leaving out models that were never released at all."""
from common import step

s = step("s06_gap.py")
AVAILABLE = ("API access", "Hosted access (no API)", "Limited access")
best = 0.0
lags = []
for rec in s["rows"]:
    if rec["accessibility"] not in AVAILABLE or rec["flop"] <= best:
        continue
    best = rec["flop"]
    match = next((r for r in s["rows"] if r["open"] and r["flop"] >= rec["flop"]
                  and r["day"] >= rec["day"]), None)
    if match is None:
        print(f"{rec['model'][:22]:23}{rec['date']}  {rec['flop']:.1e}  not yet matched")
        continue
    months = (match["day"] - rec["day"]).days / 30.44
    lags.append(months)
    print(f"{rec['model'][:22]:23}{rec['date']}  {rec['flop']:.1e}  "
          f"{match['model'][:18]:19}{months:5.1f} months")
lags.sort()
print(f"{len(lags)} matched; median {lags[len(lags) // 2]:.1f} months")
