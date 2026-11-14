import numpy as np
from catalogue import ask as ask_table
from catalogue import build
from webqa import calibrate, make_web, stated, vote

web = make_web(2)
db = build(web)
_, weight, group, _ = calibrate(web, [q for q in web.questions(300, seed=2)
                                      if not q.changing])


def by_search(q):
    return vote(stated(web, q, 10), weight=lambda p: weight[p.publisher],
                group=lambda p: group[p.publisher])


def route(q):
    """The table when it holds the entity, the web otherwise: a rule, not a model."""
    hit = db.execute("SELECT 1 FROM companies WHERE name = ?", (q.entity,)).fetchone()
    return ("table", ask_table(db, q)) if hit else ("search", by_search(q))


questions = web.questions(800, seed=1)
routed = [route(q) for q in questions]
for name in ("table", "search"):
    ks = [i for i, (r, _) in enumerate(routed) if r == name]
    for changing in (False, True):
        right = [routed[i][1] == questions[i].answer for i in ks
                 if questions[i].changing == changing]
        print(f"{name:6} {'changing' if changing else 'fixed':8}: {len(right):3} questions, "
              f"right {np.mean(right):.3f}")
routed_right = np.mean([a == q.answer for (_, a), q in zip(routed, questions, strict=True)])
alone = np.mean([by_search(q) == q.answer for q in questions])
print(f"all {len(questions)}: routed {routed_right:.3f}, search alone {alone:.3f}")
