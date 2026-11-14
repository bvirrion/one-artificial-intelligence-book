import numpy as np
from webqa import make_web, stated, vote

web = make_web()
questions = [q for q in web.questions(800, seed=1) if not q.changing]  # 400 that never change
for k in (1, 3, 5, 10):
    picked = [vote(stated(web, q, k)) for q in questions]
    right = np.mean([v == q.answer for v, q in zip(picked, questions, strict=True)])
    print(f"majority of the top {k:2} pages: right {right:.3f}")
q = next(q for q in questions if vote(stated(web, q, 5)) != q.answer)
print(q.text, "true:", q.answer)
for value, page in stated(web, q, 5):
    print(f"  {value:10} {page.publisher:18} {page.date}")
