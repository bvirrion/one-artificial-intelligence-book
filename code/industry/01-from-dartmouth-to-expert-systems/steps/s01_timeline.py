"""The timeline of chapter 1: dated events typed by hand from the pages in the chapter's
ledger. Each row names its ledger id; a row whose id is not in the ledger stops the run."""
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
print(f"{len(rows)} events from {len({r['ledger'] for r in rows})} ledger rows, none uncited")
count = Counter((r["year"] // 10 * 10, r["kind"]) for r in rows)
print("decade " + "".join(f"{k:>9}" for k in KINDS))
for decade in sorted({r["year"] // 10 * 10 for r in rows}):
    print(f"{decade}s " + "".join(f"{count[decade, k]:9d}" for k in KINDS))
