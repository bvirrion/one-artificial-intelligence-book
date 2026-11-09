import csv
from datetime import date

from lab.runcache import ROOT

rows = list(csv.DictReader(open(ROOT / "data/pretraining/logbook_events.csv", encoding="utf8")))
for run in ("OPT", "BLOOM"):
    lost = [float(r["hours_lost"]) for r in rows if r["run"] == run and r["hours_lost"]]
    print(f"{run}: {sum(lost):.1f} hours lost, stated in {len(lost)} of its rows")


def pace(run, a, b):
    """Seconds an update between the furthest update a row states on day a and on day b, every stop included."""
    reached = {d: max(int(r["update"]) for r in rows if r["run"] == run and r["date"] == d and r["update"])
               for d in (a, b)}
    days = (date.fromisoformat(b) - date.fromisoformat(a)).days
    return days * 86400 / (reached[b] - reached[a]), reached[b] - reached[a], days


s, n, d = pace("OPT", "2021-12-08", "2022-01-06")
print(f"OPT from 2021-12-08 to the end: {n:,} updates in {d} days, {s:.1f} s an update with every stop")
print(f"OPT planned: 33 days of compute for 143,052 updates, {33 * 86400 / 143052:.1f} s an update with none")
s, n, d = pace("BLOOM", "2022-03-18", "2022-07-04")
print(f"BLOOM from 2022-03-18 to 2022-07-04: {n:,} updates in {d} days, {s:.1f} s an update with every stop")
print("BLOOM planned on 2022-03-18: 105 s an update with no downtime")
