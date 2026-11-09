"""Exercise 4: the fault of s08 on rank 3, seen by a monitor that reads every rank and by one that reads rank 0 only."""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s06_runbook import outlier  # noqa: E402
from watched import read_log, run  # noqa: E402


def loss_rose(lines, factor=1.2):
    """The first step at which a rank's loss is `factor` times the lowest it has had."""
    low = {}
    for x in lines:
        low[x["rank"]] = min(low.get(x["rank"], x["loss"]), x["loss"])
        if x["loss"] > factor * low[x["rank"]]:
            return x["rank"], x["step"]
    return None


with tempfile.TemporaryDirectory() as folder:
    run(29950, folder, steps=200, wrong=(3, 110))
    lines = sorted(read_log(folder)[0], key=lambda x: (x["step"], x["rank"]))  # the ranks write in any order
rank0 = [x for x in lines if x["rank"] == 0]
print("every rank:  outlier", outlier(lines), " loss rose", loss_rose(lines))
print("rank 0 only: outlier", outlier(rank0), " loss rose", loss_rose(rank0))
