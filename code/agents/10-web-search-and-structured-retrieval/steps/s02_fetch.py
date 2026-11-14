import textwrap

import numpy as np
from webqa import make_web, read, stated

web = make_web()
questions = web.questions(400, seed=1)  # half about facts that change over the years
q = questions[0]
page = web.fetch(web.search(q.text, 1)[0].url)
print(page.url, page.date)
print(textwrap.fill(page.text, 88))
print("read:", read(page.text, q.entity, q.attribute), "| true today:", q.answer)


def on_its_date(page, q):  # what was true on the page's date
    return str(next(c.true for c in page.claims
                    if (c.entity, c.attribute) == (q.entity, q.attribute)))


rows = []
for q in questions:
    value, top = stated(web, q, k=1)[0]
    rows.append((q.changing, value == q.answer, value == on_its_date(top, q)))
rows = np.array(rows)
for changing, label in ((0, "never change"), (1, "change")):
    r = rows[rows[:, 0] == changing]
    print(f"facts that {label:12}: {len(r)}, top page right today {r[:, 1].mean():.3f}, "
          f"on its own date {r[:, 2].mean():.3f}")
