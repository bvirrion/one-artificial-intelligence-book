"""Chart data for chapter 22, read from the captured outputs: the running p-value of
one A/A test (s06), the share of A/A tests stopped against the number of looks, naive
and sequential (s07), and the users a lift in revenue needs, with and without CUPED
(s10), the latter scaled from the printed 1 % figures as 1 / lift^2."""
import csv
import re
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata" / "production-ml" / HERE.name


def text(step):
    return (HERE / "outputs" / f"{step}.txt").read_text(encoding="utf8")


def write(name, header, rows):
    with (OUT / name).open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    line = re.search(r"^A/A test aa-\d+, p by day: (.*)$", text("s06_peeking"), re.M)
    write("running_p.csv", ["day", "p"],
          [[d + 1, p] for d, p in enumerate(line.group(1).split())])
    rows = re.findall(r"^  .{16} +(\d+) looks +([0-9.]+) +([0-9.]+)$",
                      text("s07_sequential"), re.M)
    write("looks.csv", ["looks", "naive", "sequential"], rows)
    need = {name: int(n.replace(",", "")) for name, n in re.findall(
        r"^  (revenue|CUPED revenue) +lift .*1 % needs ([0-9,]+) an arm$",
        text("s10_cuped"), re.M)}
    write("users.csv", ["lift_percent", "plain", "cuped"],
          [[lift, round(need["revenue"] / lift**2), round(need["CUPED revenue"] / lift**2)]
           for lift in range(1, 11)])


if __name__ == "__main__":
    main()
