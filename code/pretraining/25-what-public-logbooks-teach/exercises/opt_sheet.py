import csv
from types import SimpleNamespace

from lab.runcache import ROOT
from lab.runplan import plan

rows = [r for r in csv.DictReader(open(ROOT / "data/pretraining/logbook_events.csv", encoding="utf8"))
        if r["run"] == "OPT"]
hangs, failures = sum(r["class"] == "hang" for r in rows), sum(r["class"] in ("hardware", "hang") for r in rows)
opt = SimpleNamespace(d=12288, heads=96, blocks=96, block_size=2048, batch=1024, vocab_size=50272)
day = 86400
for name, job_hours in (("notes, a failure every 12 h", 12.0), (f"table, {failures} in 56 days", 56 * 24 / failures)):
    sheet = plan(opt, 300e9, 300e9 / (33 * day), machines=124, mtbf_hours=124 * job_hours, ckpt_seconds=60.0,
                 restart_seconds=70 * 60, interval=250 * 33 * day / 143052)
    print(f"{name}: failures {sheet.lines['failures'] / day:.1f} days, sheet {sheet.seconds / day:.1f} days, "
          f"{56 - sheet.seconds / day:.1f} on no line")
print(f"hangs in the table {hangs} of {failures} failures; at the notes' rate {hangs * 112 / failures:.1f}")
print(f"{'found after':>12s}{'table hangs, days':>19s}{'scaled hangs, days':>20s}")
for delay in (1, 3, 6, 12):
    print(f"{delay:10d} h{hangs * delay / 24:19.2f}{hangs * 112 / failures * delay / 24:20.2f}")
