"""Where the firms state ranges at all, by where the posting is; and how a posting's other
ranges compare with the one it states for California, New York or Washington."""
import csv
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]


def load(name):
    return list(csv.DictReader((ROOT / "data/industry" / name).open(encoding="utf8")))


def quantile(bands, q):
    total, seen = sum(bands.values()), 0
    for b in sorted(bands):
        seen += bands[b]
        if seen >= q * total:
            return b


places = Counter()
for r in load("jobs_pay_places.csv"):
    places[r["place"], r["range_stated"]] += int(r["postings"])
    places[r["firm"], r["place"], r["range_stated"]] += int(r["postings"])
print("postings that state a range, by where the posting is:")
for p in dict.fromkeys(r["place"] for r in load("jobs_pay_places.csv")):
    n = places[p, "yes"] + places[p, "no"]
    print(f"  {p:36}{places[p, 'yes']:5} of {n:4} ({places[p, 'yes'] / n:.0%})")
x = [places["xAI", "elsewhere in the US", k] for k in ("yes", "no")]
print(f"  of which xAI elsewhere in the US: {x[0]} of {sum(x)}")
ratios = {}
for r in load("jobs_pay_tiers.csv"):
    key = r["firm"], r["tier"], r["currency"]
    ratios.setdefault(key, Counter())[float(r["ratio_band"])] += int(r["ranges"])
print("\nanother range in the same posting, midpoint over the three states' midpoint:")
for (firm, tier, cur), b in ratios.items():
    if sum(b.values()) >= 3:
        print(f"  {firm:9} {tier:31} {cur} {sum(b.values()):3} ranges,"
              f" median {quantile(b, .5):.2f} (from {min(b):.2f})")
