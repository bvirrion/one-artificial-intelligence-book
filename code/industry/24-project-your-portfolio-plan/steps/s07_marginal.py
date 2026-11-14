"""Stage 4, continued: coverage against hours, for the greedy plan taken in its order and
for the best plan at each budget; the gain of each further 40 hours; and where to stop:
at the first budget whose next 40 hours add less than 5 points of the role's weight, a
threshold of ours."""
import contextlib
import io
import runpy
from pathlib import Path

HERE = Path(__file__).resolve().parent
with contextlib.redirect_stdout(io.StringIO()):
    s5 = runpy.run_path(str(HERE / "s05_greedy.py"), run_name="import")
    s6 = runpy.run_path(str(HERE / "s06_budget.py"), run_name="import")
covers, lines, STEP, STOP = s6["covers"], s6["lines"], 40, 0.05
total = sum(lines.values())


def weight(plan):
    return sum(w for k, w in lines.items() if any(covers(p, k) for p in plan)) / total


greedy = s5["greedy"](lines)[0]
rows = [(k * STEP, weight(greedy[:k]), max(0.0, s6["best"](lines, k * STEP)[1] / total))
        for k in range(0, len(greedy) + 1)]
print(f"{'hours':>5} {'greedy':>7} {'best':>6} {'next 40 h':>10}")
for (h, g, b), nxt in zip(rows, rows[1:] + [rows[-1]], strict=True):
    print(f"{h:5} {g:7.0%} {b:6.0%} {nxt[2] - b:+10.0%}")
stop = next(h for (h, _, b), nxt in zip(rows, rows[1:], strict=False) if nxt[2] - b < STOP)
print(f"stop at {stop} hours: the next 40 add less than {STOP:.0%} of the role's weight")
