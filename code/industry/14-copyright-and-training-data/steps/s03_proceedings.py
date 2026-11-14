"""Count proceedings, not complaints: follow each complaint into the case it was joined to,
on or before a day, and count what is left; then the same counts at each year's end."""
import csv
from collections import Counter
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
AS_OF = date(2026, 11, 13)
rows = list(csv.DictReader((ROOT / "data/industry/cases.csv").open(encoding="utf8")))
ids = {r["id"]: r for r in rows}
complaints = [r for r in rows if r["kind"] == "complaint"]


def root(r, when=AS_OF):
    """The proceeding a complaint is in on a day: follow 'into' while joined by then."""
    while r["into"] and date.fromisoformat(r["joined"]) <= when:
        r = ids[r["into"]]
    return r


def proceedings(when=AS_OF):
    """Each proceeding on a day, with the complaints filed by then that it holds."""
    out = {}
    for r in complaints:
        if int(r["filed"]) <= when.year:
            out.setdefault(root(r, when)["id"], []).append(r)
    return out


now = proceedings()
for pid, inside in now.items():
    p = ids[pid]
    print(f"{p['case']:28} {p['court']:16} {len(inside):2d} complaint(s)  {p['status']}")
mdl = now["mdl3143"]
kinds = Counter(r["pleading"] for r in mdl)
print(f"\nMDL: {kinds['class']} class complaints, consolidated into 1 on 2025-06-13,"
      f" and {kinds['own']} of their own")
judge = [pid for pid in now if pid == "kadrey" or ids[pid]["related"] == "kadrey"]
print(f"before the Kadrey judge: {len(judge)} proceedings, not consolidated")
filed = Counter(d for r in complaints for d in r["developers"].split(";"))
held = Counter(d for pid in now for d in ids[pid]["developers"].split(";"))
print("\ndeveloper          complaints  proceedings")
for d, n in filed.most_common():
    print(f"{d:18} {n:10d}  {held[d]:11d}")
print("\nyear end    complaints  proceedings")
for year in range(2022, 2027):
    when = min(date(year, 12, 31), AS_OF)
    p = proceedings(when)
    print(f"{when}  {sum(map(len, p.values())):10d}  {len(p):11d}")
