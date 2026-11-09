"""Write the schedule chart's data: the paper's rate at warmup 400, for widths 32 and 64."""
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "deep-learning" / HERE.name


def paper_rate(step, d, warmup=400):
    """The same formula as s09_train.py, step counted from 1."""
    return d**-0.5 * min(step**-0.5, step * warmup**-1.5)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "rate.csv").open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["step", "d32", "d64"])
        for step in range(1, 2001, 10):
            out.writerow([step, f"{paper_rate(step, 32):.6f}", f"{paper_rate(step, 64):.6f}"])


if __name__ == "__main__":
    main()
