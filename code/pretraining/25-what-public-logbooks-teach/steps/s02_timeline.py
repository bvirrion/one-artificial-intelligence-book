import csv
from collections import Counter
from datetime import date

from lab.runcache import ROOT

rows = list(csv.DictReader(open(ROOT / "data/pretraining/logbook_events.csv", encoding="utf8")))
CLASSES = ("hardware", "hang", "throughput", "infrastructure", "software", "instability", "planned", "unstated")
RUNS = ("OPT", "BLOOM")
FAILURES = ("hardware", "hang", "throughput")  # a machine or the job stopped or slowed
for run in RUNS:
    mine = [r for r in rows if r["run"] == run and r["date"]]  # one BLOOM row says only "2022-04-XX"
    start = date.fromisoformat(mine[0]["date"])
    days = [(date.fromisoformat(r["date"]) - start).days for r in mine]
    weeks = Counter(d // 7 for d in days)
    failed = sorted(d for d, r in zip(days, mine, strict=True) if r["class"] in FAILURES)
    gaps = [b - a for a, b in zip(failed, failed[1:], strict=False)]
    print(f"{run}: {days[-1]} days; events a week " + " ".join(f"{weeks[w]}" for w in range(days[-1] // 7 + 1)))
    print(f"  {len(failed)} failures; longest gap {max(gaps)} days, from day {failed[gaps.index(max(gaps))]}; "
          f"busiest week {max(weeks, key=weeks.get) + 1} with {max(weeks.values())} events")
