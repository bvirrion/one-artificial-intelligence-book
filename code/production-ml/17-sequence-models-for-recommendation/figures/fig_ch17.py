"""Chart data for chapter 17: recall at 10 against the history kept, and the last
position's attention by how far back, both read from the steps' captured outputs."""
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata" / "production-ml" / HERE.name


def lines(step):
    return (HERE / "outputs" / f"{step}.txt").read_text(encoding="utf8").splitlines()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "length.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["kept", "factorisation", "transitions", "right", "left"])
        for line in lines("s09_length"):
            if line.split()[0].isdigit():  # one row per number of items kept
                w.writerow(line.split())
    with (OUT / "attention.csv").open("w", newline="") as f:
        w = csv.writer(f)
        rows = {}
        for line in lines("s08_attention"):
            parts = line.split()
            if len(parts) > 3 and parts[1].isdigit() and parts[2] == "2":  # block 2
                rows[parts[0]] = parts[3:]
        w.writerow(["lag", *rows])
        for lag in range(len(rows["taste"])):
            w.writerow([lag, *(rows[k][lag] for k in rows)])


if __name__ == "__main__":
    main()
