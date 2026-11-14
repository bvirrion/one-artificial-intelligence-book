"""Write the chart data of ch. 22: the reversal rate against seeds per method for the three
tasks (s03); the reversal rate on digits over seeds and an equal tuning budget (s05); and the
published-style table against the corrected claim (s01, s07)."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
OUT = ROOT / "figdata/evaluation/22-project-how-seeds-flip-a-conclusion"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(HERE / "steps"))
from flips import accuracy, claim, pool, reversal, tuned  # noqa: E402
from grid import DEFAULT, RATES, TASKS  # noqa: E402

COUNTS = (1, 2, 3, 4, 5, 7, 10, 15, 20)
rows = [f"{s}," + ",".join(f"{reversal(t, seeds=s, budget=(4, 4)):.4f}" for t in TASKS) + "\n"
        for s in COUNTS]
(OUT / "seeds.csv").write_text("seeds," + ",".join(TASKS) + "\n" + "".join(rows))

rows = [f"{x},{k - 1},{reversal('digits', seeds=s, budget=(k, k)):.4f}\n"
        for k in (1, 2, 3, 4) for x, s in enumerate(COUNTS)]
(OUT / "surface.csv").write_text("x,y,rate\n" + "".join(rows))

rows = []
for x, task in enumerate(TASKS):
    items = list(range(pool(task)))
    a = accuracy(task, "A", DEFAULT[task], [0], items)
    b = accuracy(task, "B", tuned(task, "B", RATES[task], [0]), [0], items)
    est, low, high, _ = claim(task)
    rows.append(f"{x},{task},{b - a:.3f},{est:.3f},{est - low:.3f},{high - est:.3f}\n")
(OUT / "tables.csv").write_text("x,task,original,corrected,minus,plus\n" + "".join(rows))
