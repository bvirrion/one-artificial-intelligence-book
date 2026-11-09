"""Write the heat map's data from the captured output of s04: the weights table, one row per output step."""
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "deep-learning" / HERE.name


def main():
    lines = (HERE / "outputs" / "s04_weights.txt").read_text(encoding="utf8").splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("weights x 100")) + 1
    rows = [line.split() for line in lines[start:start + 16]]
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "weights.csv").open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["step", "position", "weight"])
        for step, row in enumerate(rows):
            for position, weight in enumerate(row):
                out.writerow([step, position, int(weight) / 100])


if __name__ == "__main__":
    main()
