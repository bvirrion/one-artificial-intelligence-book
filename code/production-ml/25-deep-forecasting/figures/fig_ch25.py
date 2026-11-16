"""Chart data for chapter 25: MASE against series length for the local and global
models (read from s05's output); store 0's item 30 in its first three weeks with the
seasonal naive copy of its first week and the 0.5 and 0.9 quantiles (read from s08's
output); and the expected stock cost by quantile stocked (read from s09's output)."""
import csv
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata" / "production-ml" / HERE.name
sys.path.insert(0, str(HERE / "steps"))


def text(step):
    return (HERE / "outputs" / f"{step}.txt").read_text(encoding="utf8")


def write(name, header, rows):
    with (OUT / name).open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def main():
    from demand import ITEM, STORE, Y
    OUT.mkdir(parents=True, exist_ok=True)
    rows = re.findall(r"^\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+[+-][\d.]+ \+- [\d.]+$",
                      text("s05_length"), re.M)
    write("length.csv", ["days", "snaive", "hw", "gbm"], rows)
    s = [k for k in range(len(Y)) if ITEM[k] == 30 and STORE[k] == 0][0]
    ahead = {int(d): (q50, q90) for d, _, q50, q90 in
             re.findall(r"^  (\d{3}) (\d+) ([\d.]+) ([\d.]+)$", text("s08_quantile"), re.M)}
    out = []
    for d in range(653, 674):
        q50, q90 = ahead.get(d, ("nan", "nan"))
        copy = f"{Y[s, 653 + (d - 660) % 7]:.0f}" if d >= 660 else "nan"
        out.append([d, f"{Y[s, d]:.0f}", copy, q50, q90])
    write("newitem.csv", ["day", "sold", "snaive", "q50", "q90"], out)
    costs = re.findall(r"^  (0\.\d\d)  ([\d.]+)$", text("s09_stock"), re.M)
    write("cost.csv", ["level", "cost"], costs)
    assert len(rows) == 6 and len(ahead) == 14 and len(costs) == 7


if __name__ == "__main__":
    main()
