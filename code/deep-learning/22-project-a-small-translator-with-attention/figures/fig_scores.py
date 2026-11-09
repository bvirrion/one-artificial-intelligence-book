"""Write the chart of s09, exact sentences by length, from its captured output."""
import csv
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "deep-learning" / HERE.name


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    text = (HERE / "outputs" / "s09_uniform.txt").read_text(encoding="utf8")
    rows = re.findall(r"^ +(\d+) words \( *\d+\) +([\d.]+) +([\d.]+)$", text, re.M)
    assert len(rows) == 8, rows
    with (OUT / "uniform.csv").open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["words", "uniform", "attention"])
        out.writerows(rows)


if __name__ == "__main__":
    main()
