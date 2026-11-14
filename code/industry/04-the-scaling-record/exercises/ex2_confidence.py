"""Exercise 2: the largest estimate of each year from 2018, with Epoch's confidence label."""
from common import step

rows = step("s05_trend.py")["rows"]
best = {}
for r in rows:
    y = r["date"][:4]
    if y >= "2018" and (y not in best or float(r["compute"]) > float(best[y]["compute"])):
        best[y] = r
for y, r in sorted(best.items()):
    print(f"{y}: {float(r['compute']):.2g} FLOP  {r['confidence']:11} {r['model']}")
counts = {c: sum(r["confidence"] == c for r in best.values()) for c in ("Confident", "Likely", "Speculative")}
print(counts)
