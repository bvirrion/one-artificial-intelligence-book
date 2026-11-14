import numpy as np
from lab.evalstats import mean_ci
from webqa import calibrate, make_web, stated, vote

web = make_web(2)
known = [q for q in web.questions(300, seed=2) if not q.changing]  # answers checked by hand
quality, weight, group, marks = calibrate(web, known)
for s in sorted(quality, key=quality.get, reverse=True):
    print(f"{s:18} quality {quality[s]:.3f}  right {mean_ci(marks[s], method='wilson')}  "
          f"group {group[s]}")
questions = [q for q in web.questions(800, seed=1) if not q.changing]
rules = {"majority": {}, "one vote a group": {"group": lambda p: group[p.publisher]},
         "weighted": {"weight": lambda p: weight[p.publisher]},
         "weighted, a group": {"weight": lambda p: weight[p.publisher],
                               "group": lambda p: group[p.publisher]}}
for k in (5, 10):
    for name, kw in rules.items():
        right = np.mean([vote(stated(web, q, k), **kw) == q.answer for q in questions])
        print(f"top {k:2}, {name:17}: right {right:.3f}")
