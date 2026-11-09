"""Chart data: every dated event of the two records by day and class (the table of s01), the update each record
says it reached against the day, with each team's own plan (s04), and the median training loss of the analogue's
runs, seed 1 (s06). Writes through lab.runlog.write_csv."""
import csv
import re
from datetime import date
from pathlib import Path

from lab.runlog import write_csv

HERE = Path(__file__).resolve().parent.parent
ROOT = HERE.parents[2]
OUT = ROOT / "figdata" / "pretraining" / HERE.name
CLASSES = ("hardware", "hang", "throughput", "infrastructure", "software", "instability", "planned", "unstated")
TOTAL = {"OPT": 143_052, "BLOOM": 115_311}  # each run's planned updates, from its record

if __name__ == "__main__":
    rows = list(csv.DictReader(open(ROOT / "data/pretraining/logbook_events.csv", encoding="utf8")))
    for run in TOTAL:
        mine = [r for r in rows if r["run"] == run and r["date"]]
        start = date.fromisoformat(mine[0]["date"])
        days = [(date.fromisoformat(r["date"]) - start).days for r in mine]
        write_csv(OUT / f"events_{run.lower()}.csv", day=days, cls=[CLASSES.index(r["class"]) + 1 for r in mine])
        reached = [(d, 100 * int(r["update"]) / TOTAL[run]) for d, r in zip(days, mine, strict=True) if r["update"]]
        write_csv(OUT / f"progress_{run.lower()}.csv", day=[d for d, _ in reached], share=[s for _, s in reached])
    bloom_plan = 7 + (115_311 - 12_695) * 105 / 86400  # the chronicle's plan of 2022-03-18, day 7
    write_csv(OUT / "plans.csv", opt_day=[0, 33], opt_share=[0, 100], bloom_day=[7, bloom_plan],
              bloom_share=[100 * 12_695 / 115_311, 100])
    text = (HERE / "outputs" / "s06_analogue.txt").read_text(encoding="utf8").split("seed 1, median")[1]
    curves = {re.sub(r"\W+", "_", m[0].strip()).strip("_"): [float(x) for x in m[1].split()]
              for m in re.findall(r"^  ([a-z][a-z0-9 ,]+?)\s{2,}([\d. ]+)$", text, re.M)}
    write_csv(OUT / "analogue.csv", update=list(range(50, 1000, 100)), **curves)
