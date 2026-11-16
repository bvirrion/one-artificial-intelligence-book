"""Chart data for chapter 28, read from the outputs: each estimate against its
measurement (s05, s06), and the test's running estimate with both intervals (s08)."""
import csv
import re
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata" / "production-ml" / HERE.name


def text(stem):
    return (HERE / "outputs" / f"{stem}.txt").read_text(encoding="utf8")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = re.findall(r"^(\S[^\n]*?) +([\d.]+) +([\d.]+) +([\d.]+)$", text("s06_estimates"),
                      re.M)
    service = re.search(r"inside the process: mean ([\d.]+) ms", text("s05_service"))
    rows.append(("service time a request, ms", "4.0", service.group(1),
                 f"{float(service.group(1)) / 4.0:.3f}"))
    with (OUT / "estimates.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["row", "estimate", "measured", "ratio"])  # rows in the order above
        w.writerows([i, *r[1:]] for i, r in enumerate(rows))
    days = re.findall(r"^ *(\d+) +[\d,]+ +([\d.]+) +([\d.]+) +([+-][\d.]+) \[([+-][\d.]+), "
                      r"([+-][\d.]+)\] \[([+-][\d.]+), ([+-][\d.]+)\]$", text("s08_abtest"),
                      re.M)
    with (OUT / "running.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["day", "control", "treatment", "diff", "low", "high", "avlow", "avhigh"])
        w.writerows(days)


if __name__ == "__main__":
    main()
