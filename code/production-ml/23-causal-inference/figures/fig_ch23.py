"""Chart data for chapter 23: mean weekly orders a market of the two groups (recomputed
from the seeded panel of s01, whose before and after means the tests check), the event
study's gaps and half-widths, parallel-looking and accelerating (read from the outputs
of s06 and s09), and each estimator's mean error against the strength of selection
(read from s08's output)."""
import csv
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata" / "production-ml" / HERE.name
sys.path.insert(0, str(HERE / "steps"))
from promo import load  # noqa: E402


def text(step):
    return (HERE / "outputs" / f"{step}.txt").read_text(encoding="utf8")


def write(name, header, rows):
    with (OUT / name).open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def event(step):
    """The 52 gaps and 52 half-widths an event-study output prints."""
    blocks = re.split(r"^event study, half-width:$", text(step), flags=re.M)
    grab = [[float(v) for line in re.findall(r"^  weeks [ \d]+- ?\d+ (.*)$", b, re.M)
             for v in line.split()] for b in blocks]
    assert len(grab[0]) == len(grab[1]) == 52
    return grab


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    panel = load(seed=0)
    weekly = panel.groupby(["week", "treated"]).orders.mean().unstack()
    write("weekly.csv", ["week", "opted", "others"],
          [[w, f"{r[1]:.1f}", f"{r[0]:.1f}"] for w, r in weekly.iterrows()])
    (g0, h0), (g1, h1) = event("s06_event"), event("s09_accelerating")
    write("event.csv", ["week", "gap", "half", "gap_acc", "half_acc"],
          [[w, g0[w], h0[w], g1[w], h1[w]] for w in range(52)])
    rows = re.findall(r"^  (\d\.\d) +([-+0-9. ]+?) +(\d+\.\d)$", text("s08_selection"), re.M)
    write("bias.csv", ["selection", "growth", "adjusted", "weighted", "trends"],
          [[s, *vals.split()] for s, vals, _ in rows])


if __name__ == "__main__":
    main()
