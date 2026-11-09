import csv

from lab.runcache import ROOT

rows = list(csv.DictReader(open(ROOT / "data/pretraining/logbook_events.csv", encoding="utf8")))
CHECKS = {"the update reached": lambda r: bool(r["update"]),
          "the hours lost": lambda r: bool(r["hours_lost"]),
          "a cause found": lambda r: r["class"] not in ("hang", "unstated")}
print(f"{'rows that state':20s}{'OPT':>8s}{'BLOOM':>9s}")
for name, check in CHECKS.items():
    print(f"{name:20s}" + "".join(f"{sum(map(check, mine)):5d}/{len(mine):<3d}"
                                  for mine in ([r for r in rows if r["run"] == run] for run in ("OPT", "BLOOM"))))
