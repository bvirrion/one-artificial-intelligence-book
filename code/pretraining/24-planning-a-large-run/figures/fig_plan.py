"""Chart data: the drawn finish times of the invented month-long run, with the rate known exactly and to 3 % (s06);
and the P90 of the large run's sheet at each assumption's low and high value (s10). Writes through
lab.runlog.write_csv."""
import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from lab.runlog import write_csv
from lab.runplan import finish_time, plan

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "pretraining" / HERE.name


@dataclass(frozen=True)
class Shape:  # s05's invented run
    d: int = 4096
    heads: int = 32
    blocks: int = 32
    block_size: int = 4096
    batch: int = 1024


def month(rate_sd):
    machines, mtbf, save = 2048, 50_000.0, 60.0
    young = math.sqrt(2 * save * mtbf / machines * 3600)
    return plan(Shape(), 1e12, 1e12 / (30 * 86400), machines=machines, mtbf_hours=mtbf, ckpt_seconds=save,
                restart_seconds=600.0, interval=young, rate_sd=rate_sd)


edges = np.arange(28.5, 34.51, 0.05)
counts = {}
for name, sd in (("exact", 0.0), ("spread", 0.03)):
    p = month(sd)
    counts[name] = np.histogram(finish_time(p) / 86400, bins=edges)[0] / 10000 / 0.05  # a density, per day
write_csv(OUT / "finish.csv", days=(edges[:-1] + edges[1:]) / 2, **counts)
write_csv(OUT / "planned.csv", days=[month(0.0).seconds / 86400] * 2, y=[0.0, 10.0])

rows = (HERE / "outputs" / "s10_large.txt").read_text(encoding="utf8").splitlines()
base = float(re.search(r"P90 ([\d.]+) days", "\n".join(rows)).group(1))
table = [line for line in rows if re.match(r"^(TFLOP|MTBF|save|restart|rate)", line)]
low = [float(line.split()[-3]) - base for line in table]
high = [float(line.split()[-1]) - base for line in table]
write_csv(OUT / "sensitivity.csv", y=list(range(len(table))), low=low, high=high)
