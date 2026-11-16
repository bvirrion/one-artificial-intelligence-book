"""Chart data for chapter 26, read from the steps' outputs: the weekly retention curves
of the first four sign-up cohorts (s03), the new version's effect on thumbs up and on
the share solved, week by week, with 95 % intervals (s08), and the share of shipped
changes that lose on the goal against the proxy's correlation with it (s11)."""
import csv
import re
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata" / "production-ml" / HERE.name
NUM = r"([+-]?[\d.]+)"


def text(step):
    return (HERE / "outputs" / f"{step}.txt").read_text(encoding="utf8")


def write(name, header, rows):
    with (OUT / name).open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cohorts = re.findall(r"^week (\d) +\d+ +" + " +".join([NUM] * 5) + "$",
                         text("s03_cohorts"), re.M)
    write("retention.csv", ["k"] + [f"c{c[0]}" for c in cohorts],
          [[k] + [c[k + 1] for c in cohorts] for k in range(5)])
    weekly = re.findall(rf"^ +(\d) +{NUM} \[{NUM}, {NUM}\] +{NUM} \[{NUM}, {NUM}\]$",
                        text("s08_novelty"), re.M)
    write("weekly.csv", ["week", "thumbs", "tlo", "thi", "solved", "slo", "shi"], weekly)
    rows = re.findall(rf"^ +{NUM} +{NUM} +{NUM} +{NUM}$", text("s11_portfolio"), re.M)
    write("portfolio.csv", ["rho", "any", "significant", "formula"], rows)


if __name__ == "__main__":
    main()
