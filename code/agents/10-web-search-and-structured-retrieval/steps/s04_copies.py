import numpy as np
from webqa import make_web, stated, vote

questions = [q for q in make_web().questions(800, seed=1) if not q.changing]
for copiers in (0, 1, 2):
    web = make_web(copiers)  # the same pages, and more sites copying Quick Facts
    right = np.mean([vote(stated(web, q, 5)) == q.answer for q in questions])
    print(f"{copiers} more copy sites, {len(web.pages)} pages: "
          f"majority of 5 right {right:.3f}")
q = next(q for q in questions if vote(stated(web, q, 5)) != q.answer
         and len({p.text for _, p in stated(web, q, 5)}) == 2)
print(q.text, "true:", q.answer)
for value, page in stated(web, q, 5):
    print(f"  {value:10} {page.publisher:18} {page.date}  {page.url}")
same = np.mean([vote(stated(web, q, 10), group=lambda p: p.text) == q.answer
                for q in questions])
print(f"one vote per distinct text, top 10: right {same:.3f}")
