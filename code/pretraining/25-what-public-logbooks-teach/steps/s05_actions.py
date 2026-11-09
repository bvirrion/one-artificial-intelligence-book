import csv
import textwrap
from collections import Counter

from lab.runcache import ROOT

rows = list(csv.DictReader(open(ROOT / "data/pretraining/logbook_events.csv", encoding="utf8")))
ACTIONS = ("restart", "replace_node", "rollback", "lr_cut", "clip_cut", "optimiser_change", "fix_code", "wait", "other")
CLASSES = {"hardware": "hardware", "hang": "hang", "throughput": "slow", "infrastructure": "infra",
           "software": "software", "instability": "unstable", "planned": "planned"}  # short column heads
for run in ("OPT", "BLOOM"):
    count = Counter((r["action"], r["class"]) for r in rows if r["run"] == run)
    print(f"{run:18s}" + "".join(f"{head:>9s}" for head in CLASSES.values()))
    for a in ACTIONS:
        if any(count[a, c] for c in CLASSES):
            print(f"  {a:16s}" + "".join(f"{count[a, c]:9d}" for c in CLASSES))
recipe = [r for r in rows if r["action"] in ("lr_cut", "clip_cut", "optimiser_change")]
print(f"changes to the recipe: {len(recipe)}, {sum(r['run'] == 'OPT' for r in recipe)} of them in OPT's run")
for r in recipe:
    event = textwrap.shorten(r["event"], 62, placeholder=" ...")
    print(f"  {r['date']} {r['update'] or '':>6s} {r['action']:16s} {event}")
