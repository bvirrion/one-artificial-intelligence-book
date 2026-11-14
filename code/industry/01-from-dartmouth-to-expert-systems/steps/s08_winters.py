"""Each thread of the timeline (one programme, one idea) from its first event to its last:
the years a promise lived. Data for the timeline chart; the winters' shading is a choice."""
import csv
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
LEDGER = ROOT / "sources/industry/01-from-dartmouth-to-expert-systems.md"
KINDS = ("promise", "result", "critique", "funding")


def ledger_ids(path):
    """The ids of the ledger's fact rows: F1, F2 and so on."""
    return set(re.findall(r"^\| (F\d+) \|", path.read_text(encoding="utf8"), re.M))


def load(path):
    rows = list(csv.DictReader(path.open(encoding="utf8")))
    for r in rows:
        r["year"] = int(r["year"])
    return rows


rows = load(ROOT / "data/industry/timeline.csv")
missing = [r["event"] for r in rows if r["ledger"] not in ledger_ids(LEDGER)]
assert not missing, f"rows without a ledger row: {missing}"
threads = {}
for r in sorted(rows, key=lambda r: r["year"]):
    threads.setdefault(r["thread"], []).append(r)
for name, events in threads.items():
    a, z = events[0], events[-1]
    if len(events) > 1:
        print(f"{name:19} {a['year']} {a['kind']:8} -> {z['year']} {z['kind']:8} "
              f"{z['year'] - a['year']:2d} yr, {len(events)} events")
ends = Counter(events[-1]["kind"] for events in threads.values() if len(events) > 1)
print(f"how the {sum(ends.values())} threads of two events or more end: {dict(ends)}")
