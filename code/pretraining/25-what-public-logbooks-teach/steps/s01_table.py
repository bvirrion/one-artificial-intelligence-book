import csv
from collections import Counter

from lab.runcache import ROOT

rows = list(csv.DictReader(open(ROOT / "data/pretraining/logbook_events.csv", encoding="utf8")))
CLASSES = ("hardware", "hang", "throughput", "infrastructure", "software", "instability", "planned", "unstated")
RUNS = ("OPT", "BLOOM")
count = Counter((r["run"], r["class"]) for r in rows)
for run in RUNS:
    mine = [r for r in rows if r["run"] == run]
    sources = sorted({r["source"] for r in mine})
    print(f"{run}: {len(mine)} events from {', '.join(sources)}, {mine[0]['date']} to {mine[-1]['date']}")
print(f"{'class':16s}" + "".join(f"{run:>7s}" for run in RUNS))
for c in CLASSES:
    print(f"{c:16s}" + "".join(f"{count[run, c]:7d}" for run in RUNS))
print(f"every row has a source and a location: {all(r['source'] and r['location'] for r in rows)}; "
      f"with an update: {sum(bool(r['update']) for r in rows)}, "
      f"with hours lost: {sum(bool(r['hours_lost']) for r in rows)}")
