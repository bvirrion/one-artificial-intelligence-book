"""Exact data for chapter 19's charts. confusion.csv: for each team a title names (rows, y) and
each team the text names most (columns, x), the research postings. lines.csv: for each team,
the share of its qualification sentences that some book covers, then of those no book covers,
by what they ask for in four groups, in percent of all the team's sentences."""
import contextlib
import csv
import io
import runpy
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
OUT = ROOT / "figdata" / "industry" / HERE.name


def run(name):
    with contextlib.redirect_stdout(io.StringIO()):
        return runpy.run_path(str(HERE / "steps" / name), run_name="figure")


def write(name, header, rows):
    with (OUT / name).open("w", newline="", encoding="utf8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    s2 = run("s02_text.py")
    teams = s2["TEAMS"]
    write("confusion.csv", ["x", "y", "postings"],
          [[x, y, s2["c"][a, b]] for y, a in enumerate(teams + ["none"]) for x, b in enumerate(teams)])
    s5 = run("s05_gaps.py")
    groups = {"software": ["software engineering"],
              "research": ["degree or research record", "research method", "evaluation, spelled out"],
              "people": ["collaboration and communication", "disposition"],
              "other": ["years of experience", "human data and tooling", "a science or other domain", "other"]}
    assert sorted(k for v in groups.values() for k in v) == sorted(s5["kinds"])
    rows = []
    for y, t in enumerate(teams):
        n = s5["lines"][t, "lines"]
        rows.append([y, round(100 * s5["lines"][t, "covered"] / n, 2)]
                    + [round(100 * sum(s5["g"][t, k] for k in ks) / n, 2) for ks in groups.values()])
    write("lines.csv", ["y", "covered"] + list(groups), rows)


if __name__ == "__main__":
    main()
