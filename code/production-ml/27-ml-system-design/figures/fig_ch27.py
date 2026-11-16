"""Chart data for chapter 27, read from s04's output: the p50 and p99 of the slowest of
k shards, and the share of requests over the stage's 30 ms budget."""
import csv
import re
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata" / "production-ml" / HERE.name


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    text = (HERE / "outputs" / "s04_budget.txt").read_text(encoding="utf8")
    rows = re.findall(r"^ +(\d+) +([\d.]+) +([\d.]+) +([\d.]+)$", text, re.M)
    with (OUT / "fanout.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["k", "p50", "p99", "over"])
        w.writerows(rows)


if __name__ == "__main__":
    main()
