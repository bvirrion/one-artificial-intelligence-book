"""Exercise 7: the fictional paper's table rebuilt from chapter 22's grid, seeds 0 to 4, as
it was made (baseline at its default, ours at its best rate), and with both methods tuned
over the same four rates on validation."""
import sys
from pathlib import Path
from statistics import mean, stdev

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
sys.path.insert(0, str(HERE.parent / "22-project-how-seeds-flip-a-conclusion" / "steps"))
from flips import cells, tuned  # noqa: E402
from grid import DEFAULT, RATES  # noqa: E402
from paper import TABLE  # noqa: E402

BEST = {"digits": 0.01, "wine": 0.03, "addition": 0.0005}  # the rates the paper used


def row(task, method, lr):
    acc = [100 * x.mean().item() for x in cells(task, method)[lr][1][:5]]
    return mean(acc), stdev(acc)


for task, (_, _, m1, s1, m2, s2) in TABLE.items():
    a, b = row(task, "A", DEFAULT[task]), row(task, "B", BEST[task])
    print(f"{task:<9}printed {m1:.2f} {s1:.2f} | {m2:.2f} {s2:.2f}   rebuilt "
          f"{a[0]:.2f} {a[1]:.2f} | {b[0]:.2f} {b[1]:.2f}")
    fair = [row(task, m, tuned(task, m, RATES[task], list(range(5))))[0] for m in "AB"]
    print(f"{'':<9}equal budget, tuned on validation: {fair[0]:.2f} | {fair[1]:.2f}, "
          f"gain {fair[1] - fair[0]:+.2f}")
