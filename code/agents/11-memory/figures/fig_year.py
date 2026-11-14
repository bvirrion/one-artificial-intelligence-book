"""Figure: the share of requests answered right, month by month over the year, under two
write policies, for all requests and for those about a fact that has changed (a month is 30
days; the twelfth runs to day 364). Writes
figdata/agents/11-memory/year.csv; a month with fewer than 20 such requests is left empty."""
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from year import replay  # noqa: E402

OUT = HERE.parents[2] / "figdata/agents" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)


def share(rows):
    return f"{sum(rows) / len(rows):.3f}" if len(rows) >= 20 else ""


columns = {}
for rule, supersede in ((False, False), (True, True)):
    _, graded = replay(rule=rule, supersede=supersede)
    for month in range(12):
        now = [(r, c) for _, d, _, r, c in graded if min(d // 30, 11) == month]
        columns.setdefault(month + 1, []).extend([share([r for r, _ in now]),
                                                  share([r for r, c in now if c])])
with open(OUT / "year.csv", "w", newline="") as f:
    csv.writer(f).writerows([["month", "append_all", "append_changed", "policy_all",
                              "policy_changed"]] + [[m] + v for m, v in columns.items()])
