"""Exercise 5: B and A on each day of the week, as the share of last-word requests grows."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab.evalstats import paired_diff  # noqa: E402
from traffic import mix, serve, week  # noqa: E402

convs = week()
right = {v: [float(r.strip() == c.answer) for r, c in zip(serve(v, convs), convs, strict=True)]
         for v in ("A", "B")}
for day in range(7):
    idx = [i for i, c in enumerate(convs) if c.day == day]
    a, b = ([right[v][i] for i in idx] for v in ("A", "B"))
    print(f"day {day}  last words {mix(day)['last_word']:.2f}  A {sum(a) / len(a):.3f}  "
          f"B {sum(b) / len(b):.3f}  B - A {paired_diff(b, a).interval.fmt()}")
