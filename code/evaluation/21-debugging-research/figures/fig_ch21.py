"""Write the chart data of ch. 21: the check-by-bug detection matrix (s04), and the expected
cost of every one of the 720 orders of the six checks, sorted, with the rank of two named
orders (s06)."""
import itertools
import sys
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
OUT = ROOT / "figdata/evaluation/21-debugging-research"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(HERE / "steps"))
from checklist import CHECKS, COST  # noqa: E402
from trial import BUGS, pipeline  # noqa: E402

bugs = [None, *BUGS]
rows, catches = [], {}
for y, bug in enumerate(bugs):
    cfg = pipeline(bug) if bug else pipeline()
    catches[bug] = {c for c, f in CHECKS.items() if f(cfg)}
    rows += [f"{x},{len(bugs) - 1 - y},{int(c in catches[bug])}\n" for x, c in enumerate(CHECKS)]
(OUT / "matrix.csv").write_text("x,y,alarm\n" + "".join(rows))


def cost(order):
    return mean(sum(COST[c] for c in order[:next(i for i, c in enumerate(order)
                                               if c in catches[b]) + 1]) for b in BUGS)


costs = sorted(cost(o) for o in itertools.permutations(CHECKS))
(OUT / "orders.csv").write_text("rank,cost\n" + "".join(
    f"{i + 1},{c:.4f}\n" for i, c in enumerate(costs)))
named = {"as listed": (cost(list(CHECKS)), "south east"),
         "cheapest first": (cost(sorted(CHECKS, key=COST.get)), "north west")}
(OUT / "named.csv").write_text("rank,cost,name,anchor\n" + "".join(
    f"{costs.index(c) + 1},{c:.4f},{n},{a}\n" for n, (c, a) in named.items()))
