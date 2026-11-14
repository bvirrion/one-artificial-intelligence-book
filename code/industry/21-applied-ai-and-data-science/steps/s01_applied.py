"""Chapter 17's applied family, split by title into sub-families (patterns in
derive/derive_applied.py; the first that matches wins), by firm; then product managers."""
import csv
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
FIRMS = ["Anthropic", "OpenAI", "xAI", "Cohere", "Scale AI"]
PM = "product managers (any family)"


def load(name):
    return list(csv.DictReader((ROOT / "data/industry" / name).open(encoding="utf8")))


n = Counter()
for r in load("jobs_applied.csv"):
    n[r["subfamily"], r["firm"]] += int(r["postings"])
subs = list(dict.fromkeys(s for s, _ in n if s != PM))
print(f"{'sub-family':34}" + "".join(f"{f[:9]:>10}" for f in FIRMS) + f"{'all':>6}")
for s in sorted(subs, key=lambda s: -sum(n[s, f] for f in FIRMS)):
    k = [n[s, f] for f in FIRMS]
    print(f"{s:34}" + "".join(f"{x:10}" for x in k) + f"{sum(k):6}")
tot = [sum(n[s, f] for s in subs) for f in FIRMS]
print(f"{'applied family':34}" + "".join(f"{x:10}" for x in tot) + f"{sum(tot):6}")
k = [n[PM, f] for f in FIRMS]
print(f"{'product managers, any family':34}" + "".join(f"{x:10}" for x in k)
      + f"{sum(k):6}")
