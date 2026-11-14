"""Figure: the share of 400 fixed facts answered right against the number of extra sites that
copy Quick Facts, for three rules. Writes figdata/agents/10-.../copies.csv."""
import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from webqa import calibrate, make_web, stated, vote  # noqa: E402

OUT = HERE.parents[2] / "figdata/agents" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
def scores(web, weight, group):
    questions = [q for q in web.questions(800, seed=1) if not q.changing]
    rules = (lambda q: vote(stated(web, q, 5)),
             lambda q: vote(stated(web, q, 10), group=lambda p: p.text),
             lambda q: vote(stated(web, q, 10), weight=lambda p: weight[p.publisher],
                            group=lambda p: group[p.publisher]))
    return [f"{np.mean([rule(q) == q.answer for q in questions]):.3f}" for rule in rules]


rows = []
for copiers in range(7):
    web = make_web(copiers)
    _, weight, group, _ = calibrate(web, [q for q in web.questions(300, seed=2)
                                          if not q.changing])
    rows.append([copiers, len(web.pages)] + scores(web, weight, group))
with open(OUT / "copies.csv", "w", newline="") as f:
    csv.writer(f).writerows([["copiers", "pages", "majority", "text", "weighted"]] + rows)
