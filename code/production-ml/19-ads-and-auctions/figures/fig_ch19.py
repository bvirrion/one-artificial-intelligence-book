"""Chart data for chapter 19: a bidder's expected surplus against its bid in second and
first price (the formulas, and the points simulated by steps s06 and s07), the
reliability of the served model for adv 18 and the others on day 5 (s05), and revenue,
clicks and filled slots against the reserve price (s10)."""
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata" / "production-ml" / HERE.name
V = 0.8  # the bidder's value; two rivals with values uniform on [0, 1]


def lines(step):
    text = (HERE / "outputs" / f"{step}.txt").read_text(encoding="utf8")
    return text.splitlines()[1:]  # after the `$ python` line


def points(step):
    """The bid:surplus pairs printed on the step's second line."""
    return dict(pair.split(":") for pair in lines(step)[1].split())


def write(name, header, rows):
    with (OUT / name).open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(121):
        b = i / 100
        second = V * b**2 - 2 * b**3 / 3 if b <= 1 else V - 2 / 3  # rivals truthful
        first = (V - b) * min(1.0, 1.5 * b) ** 2  # rivals bid 2/3 of their values
        rows.append([f"{b:.2f}", f"{second:.4f}", f"{first:.4f}"])
    write("surplus.csv", ["bid", "second", "first"], rows)
    s, f = points("s06_second_price"), points("s07_first_price")
    write("surplus_sim.csv", ["bid", "second", "first"], [[b, s[b], f[b]] for b in s])
    rel = []
    for line in lines("s05_calibration"):
        if line.startswith("reliability"):
            group = "planted" if "adv 18" in line else "others"
            for pair in line.split(": ", 1)[1].split(", "):
                rel.append([group, *pair.split("->")])
    write("reliability.csv", ["group", "pred", "obs"], rel)
    res = []
    for line in lines("s10_reserve"):
        if line.startswith("$"):
            r, revenue, clicks, cleared, filled = line.split()
            res.append([r[1:], revenue, clicks, cleared.rstrip("%"), filled.rstrip("%")])
    write("reserve.csv", ["reserve", "revenue", "clicks", "cleared", "filled"], res)


if __name__ == "__main__":
    main()
