import csv
import math
from collections import Counter
from datetime import date

from lab.runcache import ROOT

rows = [r for r in csv.DictReader(open(ROOT / "data/pretraining/logbook_events.csv", encoding="utf8"))
        if r["run"] == "OPT"]
start = date.fromisoformat(rows[0]["date"])
weeks = Counter((date.fromisoformat(r["date"]) - start).days // 7 for r in rows)
counts = [weeks[w] for w in range(8)]  # the eight full weeks, days 0 to 55; day 56 is the last entry's
mean = sum(counts) / len(counts)
p = 1 - sum(math.exp(-mean) * mean**k / math.factorial(k) for k in range(23))  # P(a week of 23 or more)
var = sum((c - mean) ** 2 for c in counts) / (len(counts) - 1)
print(f"weeks {counts}, mean {mean:.2f} events a week")
print(f"a steady rate: P(23 or more in a week) = {p:.5f}; in one of 8 weeks = {1 - (1 - p) ** 8:.4f}")
print(f"variance of the weekly counts {var:.1f}, {var / mean:.2f} times the mean (1 for a steady rate)")
