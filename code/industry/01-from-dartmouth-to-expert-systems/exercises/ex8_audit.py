"""Exercise 8: an audit of the timeline that s01 cannot make: do each row's year and each number
in its label appear in the text of the ledger row it cites (commas ignored)?"""
import csv
import re

from common import ROOT

ledger = (ROOT / "sources/industry/01-from-dartmouth-to-expert-systems.md").read_text(encoding="utf8")
text = {m.group(1): m.group(2) for m in re.finditer(r"^\| (F\d+) \|(.*)$", ledger, re.M)}
rows = list(csv.DictReader((ROOT / "data/industry/timeline.csv").open(encoding="utf8")))
bad = []
for r in rows:
    cited = text[r["ledger"]].replace(",", "")
    numbers = [r["year"]] + re.findall(r"\d{3,}", r["event"])
    missing = [n for n in numbers if n not in cited]
    if missing:
        bad.append((r, missing))
print(f"{len(rows)} rows; {len(rows) - len(bad)} cite a ledger row that states their year and numbers")
for r, missing in bad:
    print(f"  {r['year']} {r['event']} ({r['ledger']}): {missing} not in the cited row")
