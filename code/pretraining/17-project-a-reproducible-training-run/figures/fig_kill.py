"""Chart data: the mean training loss of the straight run and of the run killed twice, every 200 updates (s04).

It reads the captured output, so it reruns no training, and writes through lab.runlog.write_csv.
"""
from pathlib import Path

from lab.runlog import write_csv

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "pretraining" / HERE.name

if __name__ == "__main__":
    rows = (HERE / "outputs" / "s04_kill.txt").read_text(encoding="utf8").splitlines()
    start = next(i for i, row in enumerate(rows) if row.startswith("updates")) + 1
    spans = [row.split() for row in rows[start:]]
    first = [int(s[0].split("-")[0]) for s in spans]
    write_csv(OUT / "kill.csv", mid=[f + 99.5 for f in first], straight=[float(s[1]) for s in spans],
              killed=[float(s[2]) for s in spans])
