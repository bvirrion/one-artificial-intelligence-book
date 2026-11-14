"""Exercise 5: the weighted vote with source qualities estimated from fewer known answers."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from webqa import calibrate, make_web, stated, vote  # noqa: E402

web = make_web(2)
known = [q for q in web.questions(300, seed=2) if not q.changing]
questions = [q for q in web.questions(800, seed=1) if not q.changing]
for n in (10, 25, 50, len(known)):
    quality, weight, group, marks = calibrate(web, known[:n])
    rule = {"weight": lambda p, w=weight: w.get(p.publisher, 0.0),
            "group": lambda p, g=group: g.get(p.publisher, p.url)}
    right = np.mean([vote(stated(web, q, 10), **rule) == q.answer for q in questions])
    print(f"{n:3} known answers: Quick Facts {quality.get('Quick Facts', 0.5):.3f} "
          f"({len(marks.get('Quick Facts', []))} values), "
          f"groups {len(set(group.values()))}, right {right:.3f}")
