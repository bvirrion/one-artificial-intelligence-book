import csv
from collections import Counter
from types import SimpleNamespace

from lab.runcache import ROOT
from lab.runplan import plan

rows = list(csv.DictReader(open(ROOT / "data/pretraining/logbook_events.csv", encoding="utf8")))
LINE = {"hardware": "failures", "hang": "failures", "throughput": "the rate's spread", "planned": "fixed lines",
        "infrastructure": "none", "software": "none", "instability": "none", "unstated": "none"}
count = Counter((r["run"], r["class"]) for r in rows)
print(f"{'class':16s}{'OPT':>5s}{'BLOOM':>6s}  line of the sheet")
for c, line in LINE.items():
    print(f"{c:16s}{count['OPT', c]:5d}{count['BLOOM', c]:6d}  {line}")
opt = SimpleNamespace(d=12288, heads=96, blocks=96, block_size=2048, batch=1024, vocab_size=50272)
day = 86400
sheet = plan(opt, 300e9, 300e9 / (33 * day), machines=124, mtbf_hours=124 * 24 / 2,  # the notes: 2 machines a day
             ckpt_seconds=60.0, restart_seconds=70 * 60, interval=250 * 33 * day / 143052)  # 25 + 15 + 30 min
print(f"OPT's sheet: {sheet.parameters / 1e9:.0f}B parameters, {sheet.updates:,} updates, a save every "
      f"{sheet.interval / 60:.0f} min, a failure every {sheet.mtbf_hours / sheet.machines:.0f} hours")
print("  " + ", ".join(f"{k} {v / day:.1f}" for k, v in sheet.lines.items()) + " days; "
      f"total {sheet.seconds / day:.1f} days")
print(f"  the run took 56 days: {56 - sheet.seconds / day:.1f} days on no line of the sheet")
