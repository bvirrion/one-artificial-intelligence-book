"""Exercise 2: answers about facts that change. The weighted vote of s06, the majority, and
the newest page that states the fact: right today, and right on the date of the page cited."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from webqa import calibrate, make_web, stated, vote  # noqa: E402

web = make_web(2)
_, weight, group, _ = calibrate(web, [q for q in web.questions(300, seed=2) if not q.changing])
questions = [q for q in web.questions(800, seed=1) if q.changing]


def true_on(page, q):
    return str(next(c.true for c in page.claims if c.attribute == q.attribute))


rules = {"weighted vote": lambda pairs: vote(pairs, weight=lambda p: weight[p.publisher],
                                             group=lambda p: group[p.publisher]),
         "majority": vote,
         "newest page": lambda pairs: max(pairs, key=lambda vp: vp[1].date)[0]}
for name, rule in rules.items():
    today = then = 0
    for q in questions:
        pairs = stated(web, q, 10)
        value = rule(pairs)
        cited = max((p for v, p in pairs if v == value), key=lambda p: p.date)
        today += value == q.answer
        then += value == true_on(cited, q)
    print(f"{name:13}: right today {today / len(questions):.3f}, "
          f"on the newest cited date {then / len(questions):.3f}")
years = [2026 - int(max(p.date for _, p in stated(web, q, 10))[:4]) for q in questions]
print("age in years of the newest page that states the fact:",
      {a: years.count(a) for a in sorted(set(years))})
