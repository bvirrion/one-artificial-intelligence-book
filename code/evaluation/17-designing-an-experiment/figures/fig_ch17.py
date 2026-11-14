"""Write the chart data of ch. 17: each seed's accuracy under the old recipe, the control and
the new recipe (s03); and the power curves of s06 for 2 to 200 seeds."""
import sys
from math import sqrt
from pathlib import Path
from statistics import NormalDist, mean, stdev

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
OUT = ROOT / "figdata/evaluation/17-designing-an-experiment"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(HERE / "steps"))
from recipe import NEW, OLD, runs  # noqa: E402

CONTROL = {**NEW, "warmup": 0}
seeds = range(10)
old, new, control = runs(OLD, seeds), runs(NEW, seeds), runs(CONTROL, seeds)
(OUT / "seeds.csv").write_text("seed,old,control,new\n" + "".join(
    f"{s},{100 * a:.2f},{100 * c:.2f},{100 * b:.2f}\n"
    for s, a, b, c in zip(seeds, old, new, control, strict=True)))

diffs = [a - b for a, b in zip(new, control, strict=True)]
sd, effect, z = stdev(diffs), mean(diffs), NormalDist().inv_cdf(0.975)
rows = []
for n in range(2, 201):
    se = sd / sqrt(n)
    sees = 1 - NormalDist(effect, se).cdf(z * se)
    refutes = NormalDist(0.0, se).cdf(0.001 - z * se)
    rows.append(f"{n},{sees:.4f},{refutes:.4f}\n")
(OUT / "power.csv").write_text("n,sees,refutes\n" + "".join(rows))
