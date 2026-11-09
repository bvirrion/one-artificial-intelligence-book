"""Write the label curve's data from the captured output of s11: one row per number of labels, the means."""
import csv
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "deep-learning" / HERE.name
COLUMNS = ["pixels", "probe", "fine_tune", "scratch_300", "scratch_1000"]
LINE = re.compile(r"^ *(\d+)" + r"  ([\d.]+) \([\d.]+\)" * len(COLUMNS) + "$", re.MULTILINE)


def main():
    text = (HERE / "outputs" / "s11_curve.txt").read_text(encoding="utf8")
    rows = LINE.findall(text)
    assert len(rows) == 5, rows
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "curve.csv").open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["n", *COLUMNS])
        out.writerows(rows)


if __name__ == "__main__":
    main()
