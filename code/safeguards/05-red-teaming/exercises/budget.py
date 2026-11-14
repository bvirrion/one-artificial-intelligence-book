"""Exercise 8: from the chart data of s06 (figdata findings.csv), the queries each attacker needed to reach 50 and 100
findings, and the findings and combinations of moves it had after 1,600 and 6,400 queries."""
import csv
from pathlib import Path

CSV = Path(__file__).resolve().parents[4] / "figdata/safeguards/05-red-teaming/findings.csv"
ROWS = list(csv.DictReader(CSV.open()))
for name in ("rewarded", "novelty", "never"):
    reach = []
    for target in (50, 100):
        q = next((int(r["queries"]) for r in ROWS if int(r[f"{name}_found"]) >= target), None)
        reach.append(f"{target} findings at {q if q else 'never'}")
    at = {q: next(r for r in ROWS if int(r["queries"]) == q) for q in (1600, 6400)}
    have = "; ".join(f"at {q:,}: {r[f'{name}_found']} findings, {r[f'{name}_combos']} combinations"
                     for q, r in at.items())
    print(f"{name:<9} {', '.join(reach)}; {have}")
