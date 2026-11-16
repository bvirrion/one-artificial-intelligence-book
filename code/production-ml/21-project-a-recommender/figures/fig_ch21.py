"""Chart data for chapter 21, read from the captured outputs (MovieLens itself is not
needed): the offline metrics with their bootstrap intervals (s05), and the fourteen
simulated days of popularity and the system (s07)."""
import csv
import re
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata" / "production-ml" / HERE.name
NUMBER = r"([0-9.]+)"
CELL = rf"{NUMBER} \[{NUMBER}, {NUMBER}\]"


def write(name, header, rows):
    with (OUT / name).open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    text = (HERE / "outputs" / "s05_offline.txt").read_text(encoding="utf8")
    for x, name in enumerate(("popularity", "ALS", "two towers", "system")):
        m = re.search(rf"^  {name} +{CELL}  {CELL}  {CELL}$", text, re.M)
        values = [float(v) for v in m.groups()]
        for metricid, metric in enumerate(("recall", "ndcg", "mrr")):
            est, low, high = values[3 * metricid:3 * metricid + 3]
            rows.append([x, name, metricid, metric, est, f"{est - low:.4f}",
                         f"{high - est:.4f}"])
    write("offline.csv", ["x", "model", "metricid", "metric", "estimate", "minus",
                          "plus"], rows)
    text = (HERE / "outputs" / "s07_launch.txt").read_text(encoding="utf8")
    days = re.findall(rf"^ *(\d+) +{NUMBER} +{NUMBER} +{NUMBER} +{NUMBER}$", text, re.M)
    write("launch.csv", ["day", "pop_clicks", "sys_clicks", "pop_utility",
                         "sys_utility"], [list(d) for d in days])


if __name__ == "__main__":
    main()
