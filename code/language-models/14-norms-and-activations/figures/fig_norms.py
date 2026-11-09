"""Chart data from s11's table: each variant's gain with its seed range, its parameters and its time per step."""
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "language-models" / HERE.name


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    lines = (HERE / "outputs" / "s11_table.txt").read_text(encoding="utf8").splitlines()
    floor = float(lines[1].split()[-1])
    rows = []
    for i, line in enumerate(lines[3:]):
        variant, mean, spread, gain, _, parameters, ms = line.split()
        rows.append([i, variant.replace("_", " "), float(gain), float(spread) / 2, floor / 2,
                     int(parameters.replace(",", "")) / 1000, float(ms)])
    with open(OUT / "gains.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["row", "variant", "gain", "half_range", "half_floor", "kparameters", "ms"])
        writer.writerows(rows)


if __name__ == "__main__":
    main()
