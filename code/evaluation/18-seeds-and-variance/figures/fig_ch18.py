"""Write the chart data of ch. 18: the histogram of 100 seeds of the recipe and its control
(s02); the variance of one run's accuracy split by source (s03, s04); and the chance of the
right ranking against runs per recipe (s05, for gaps of 1, 2 and 3 sd)."""
import sys
from collections import Counter
from pathlib import Path
from statistics import mean, stdev

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
OUT = ROOT / "figdata/evaluation/18-seeds-and-variance"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(HERE / "steps"))
from digits import CONTROL, RECIPE, acc, right_ranking, runs, same  # noqa: E402

new = [round(300 * acc(b)) for b in runs(RECIPE, same(100))]
old = [round(300 * acc(b)) for b in runs(CONTROL, same(100))]
cn, co = Counter(new), Counter(old)
low, high = min(new + old), max(new + old)
(OUT / "hist.csv").write_text("right,acc,recipe,control\n" + "".join(
    f"{r},{100 * r / 300:.2f},{cn[r]},{co[r]}\n" for r in range(low, high + 1)))

seeds = [(i, o) for i in range(10) for o in range(10)]
grid = dict(zip(seeds, (100 * acc(b) for b in runs(RECIPE, seeds)), strict=True))
row = [mean(grid[i, o] for o in range(10)) for i in range(10)]
col = [mean(grid[i, o] for i in range(10)) for o in range(10)]
mu = mean(grid.values())
rest = sum((grid[i, o] - row[i] - col[o] + mu) ** 2 for i, o in seeds) / 81
init = max(0.0, (10 * sum((r - mu) ** 2 for r in row) / 9 - rest) / 10)
order = max(0.0, (10 * sum((c - mu) ** 2 for c in col) / 9 - rest) / 10)
p = sum(new) / 30000  # s04's binomial: the mean of the 100 ordinary seeds
items = 1e4 * p * (1 - p) / 300
(OUT / "components.csv").write_text("x,source,variance\n" + "".join(
    f"{x},{name},{v:.4f}\n" for x, (name, v) in enumerate(
        [("init", init), ("order", order), ("init x order", rest), ("images", items)])))

scores = [acc(b) for b in runs(RECIPE, same(100))]
sd, rows = stdev(scores), []
for n in range(1, 21):
    rows.append(f"{n}," + ",".join(f"{right_ranking(scores, n, k * sd):.4f}"
                                   for k in (1, 2, 3)) + "\n")
(OUT / "ranking.csv").write_text("n,k1,k2,k3\n" + "".join(rows))
