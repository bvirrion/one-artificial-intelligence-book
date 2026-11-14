"""Write the chart data of ch. 26: results a year against the cheap test's accuracy, with and
without acting on it, by formula and by simulation (s03); and the net gain from testing first
against the test's cost, for three accuracies, with the break-even cost (s05)."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
OUT = ROOT / "figdata/evaluation/26-choosing-problems"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(HERE / "steps"))
from ideas import YEAR, Idea, Test, career, rate  # noqa: E402

idea = Idea()
rows, points = ["accuracy,run,kill,nokill"], ["accuracy,simulated"]
for i in range(11):
    a = 0.5 + i * 0.05
    test = Test(1, a, a)
    nokill = YEAR * idea.prior / (test.cost + sum(idea.days) / 2)  # tested, then run anyway
    rows.append(f"{a:.2f},{rate(idea):.4f},{rate(idea, test):.4f},{nokill:.4f}")
    if i % 2 == 0:
        points.append(f"{a:.2f},{career(idea, test, years=2000).mean():.4f}")
(OUT / "accuracy.csv").write_text("\n".join(rows) + "\n")
(OUT / "simulated.csv").write_text("\n".join(points) + "\n")

rows = ["cost,a70,a80,a90"]
for c in range(0, 31):
    gains = [rate(idea, Test(c, a, a)) - rate(idea) for a in (0.7, 0.8, 0.9)]
    rows.append(f"{c}," + ",".join(f"{g:.4f}" for g in gains))
(OUT / "voi.csv").write_text("\n".join(rows) + "\n")
rows = ["accuracy,breakeven,zero"] + [f"{a},{30 * 0.9 * (2 * a - 1):.2f},0"
                                      for a in (0.7, 0.8, 0.9)]
(OUT / "breakeven.csv").write_text("\n".join(rows) + "\n")
