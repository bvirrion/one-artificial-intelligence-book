"""Chart data: the spread of a held-out estimate against its number of windows (s02), the signals of a run past its
best (s07), and the optimism of picking a checkpoint against the number of windows (s08).

It reads the captured outputs, so it reruns no training, and writes through lab.runlog.write_csv.
"""
from pathlib import Path

from lab.runlog import write_csv

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "pretraining" / HERE.name


def table(step, header):
    """The rows of numbers under the output line that starts with header, up to the first line that is not one."""
    rows = (HERE / "outputs" / f"{step}.txt").read_text(encoding="utf8").splitlines()
    start = next(i for i, row in enumerate(rows) if row.startswith(header)) + 1
    out = []
    for row in rows[start:]:
        try:
            out.append([float(v.rstrip("%")) for v in row.split()])
        except ValueError:
            break
    return out


if __name__ == "__main__":
    noise = table("s02_noise", "windows")
    write_csv(OUT / "noise.csv", windows=[r[0] for r in noise], measured=[r[1] for r in noise],
              predicted=[r[2] for r in noise])
    past = table("s07_past_best", "update")
    write_csv(OUT / "past_best.csv", update=[r[0] for r in past], training=[r[1] for r in past],
              full=[r[2] for r in past], few=[r[3] for r in past], repeated=[r[4] for r in past],
              distinct=[r[6] for r in past])
    pick = table("s08_pick", "windows")
    write_csv(OUT / "pick.csv", windows=[r[0] for r in pick], optimism=[r[3] for r in pick],
              regret=[r[4] for r in pick])
