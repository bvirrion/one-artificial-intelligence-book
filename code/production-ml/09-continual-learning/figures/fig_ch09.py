"""Chart data for chapter 9: the cost of each 30-day month of days 300-659 under four
retraining cadences, with fraud moving to the app; and the weekend problem's total
cost of days 300-539 against the retraining interval, on the slower move."""
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "exercises"))
import continual as C  # noqa: E402

OUT = HERE.parents[2] / "figdata" / "production-ml" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
RETRAIN = 500

o, X, day = C.shop()
cadences = {"never": None, "every90": 90, "every30": 30, "every7": 7}
blocks = {k: C.run(o, X, day, e, last=659)[0] for k, e in cadences.items()}
with (OUT / "monthly.csv").open("w", newline="") as f:
    out = csv.writer(f)
    out.writerow(["mid", *cadences])
    for lo in range(300, 660, 30):
        rows = (day >= lo) & (day < lo + 30)
        out.writerow([lo + 15] + [f"{C.cost(o, b[rows], rows):.1f}" for b in blocks.values()])

o, X, day = C.shop(migrate=1.0)
rows = (day >= 300) & (day <= 539)
with (OUT / "interval.csv").open("w", newline="") as f:
    out = csv.writer(f)
    out.writerow(["every", "models", "model_cost", "total"])
    for every in (7, 14, 21, 30, 45, 60, 120):
        block, fits = C.run(o, X, day, every, last=539)
        model_cost = C.cost_total(o, block[rows], rows)
        out.writerow([every, fits, f"{model_cost:.0f}", f"{model_cost + RETRAIN * fits:.0f}"])
