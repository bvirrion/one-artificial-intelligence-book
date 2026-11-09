"""Chart data: the ladder from s12's output, and the base run's curve from its saved report."""
import csv
from pathlib import Path

from lab.base_model import base_report

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "language-models" / HERE.name


def write(name, header, rows):
    with open(OUT / name, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    lines = (HERE / "outputs" / "s12_ladder.txt").read_text(encoding="utf8").splitlines()
    rows = [line.split() for line in lines[3:-1]]
    write("ladder.csv", ["row", "rung", "nats", "bits"],
          [[i, rung, nats, bits] for i, (rung, nats, bits) in enumerate(rows)])
    curve = base_report("base")["curve"]
    write("curve.csv", ["step", "train", "val", "last"],
          [[s, round(t, 4), round(v, 4), round(last, 4)]
           for s, t, v, last in zip(curve["steps"], curve["train"], curve["val"], curve["last"], strict=True)])


if __name__ == "__main__":
    main()
