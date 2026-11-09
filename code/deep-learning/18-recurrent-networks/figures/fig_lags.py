"""Write the delay-task chart's data from the captured output of s12."""
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "deep-learning" / HERE.name
LAGS = (10, 20, 30, 50, 100)


def main():
    lines = (HERE / "outputs" / "s12_gru.txt").read_text(encoding="utf8").splitlines()
    columns = {}
    for line in lines:
        if "lags 10-100:" not in line:
            continue
        head, scores = line.split("lags 10-100:")
        cell, bias = head.split()[0], head.split("gate bias")[1].strip(" :")
        columns[cell + ("" if bias == "default" else "bias")] = scores.split()
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "lags.csv").open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["lag", *columns])
        for i, lag in enumerate(LAGS):
            out.writerow([lag, *(columns[name][i] for name in columns)])


if __name__ == "__main__":
    main()
