"""Chart data from the captured outputs: validation loss at four learning rates, and train and validation by epoch."""
import csv
import math
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "language-models" / HERE.name


def write(name, header, rows):
    with open(OUT / name, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def read(step):
    return (HERE / "outputs" / f"{step}.txt").read_text(encoding="utf8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rates = {}
    for rate, values in re.findall(r"^(\de-\d\d)\s+(.*)$", read("s12_lr"), re.M):
        rates[rate] = [v if not math.isnan(float(v)) else "nan" for v in values.split()]
    names = ["3e-01", "3e-02", "3e-03", "3e-04"]
    write("lr.csv", ["step", "a", "b", "c", "d"], [(100 * i, *(rates[n][i] for n in names)) for i in range(11)])
    pattern = r"^step\s+(\d+)\s+epochs\s+([\d.]+)\s+train windows\s+([\d.]+)\s+val\s+([\d.]+)$"
    rows = re.findall(pattern, read("s13_gap"), re.M)
    write("gap.csv", ["step", "epochs", "train", "val"], rows)


if __name__ == "__main__":
    main()
