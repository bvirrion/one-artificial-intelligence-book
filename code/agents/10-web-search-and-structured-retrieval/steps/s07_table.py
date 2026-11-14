import numpy as np
from catalogue import ask as ask_table
from catalogue import build
from webqa import calibrate, make_web, stated, vote

web = make_web(2)
db = build(web)
for table in ("companies", "executives", "headcount"):
    print(f"{table:10} {db.execute(f'SELECT COUNT(*) FROM {table}').fetchone()[0]:4} rows")
_, weight, group, _ = calibrate(web, [q for q in web.questions(300, seed=2)
                                      if not q.changing])
questions = [q for q in web.questions(800, seed=1) if q.entity in web.entities
             and web.entities[q.entity].kind == "company"]
by_search = [vote(stated(web, q, 10), weight=lambda p: weight[p.publisher],
                  group=lambda p: group[p.publisher]) for q in questions]
for changing in (False, True):
    ks = [i for i, q in enumerate(questions) if q.changing == changing]
    search = np.mean([by_search[i] == questions[i].answer for i in ks])
    table = np.mean([ask_table(db, questions[i]) == questions[i].answer for i in ks])
    print(f"{len(ks)} questions about companies, {'changing' if changing else 'fixed':8} "
          f"facts: search {search:.3f}, table {table:.3f}")
town = db.execute("SELECT headquarters FROM companies GROUP BY headquarters "
                  "ORDER BY COUNT(*) DESC LIMIT 1").fetchone()[0]
n = db.execute("SELECT COUNT(*) FROM companies WHERE headquarters = ?", (town,)).fetchone()
print(f"How many companies are based in {town}? {n[0]}")
print("search:", [h.title for h in web.search(f"companies based in {town}", 3)])
