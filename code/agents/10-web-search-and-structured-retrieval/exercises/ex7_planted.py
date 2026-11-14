"""Exercise 7: plant pages that state a wrong founding year for one company, from new sites
the calibration never saw, and count how many it takes to flip each rule."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from webqa import calibrate, make_web, stated, vote  # noqa: E402

web = make_web(2)
_, weight, group, _ = calibrate(web, [q for q in web.questions(300, seed=2) if not q.changing])
q = next(q for q in web.questions(800, seed=1) if q.attribute == "founded")
rules = {"majority of 10": {},
         "weighted, unknown sites 0": {"weight": lambda p: weight.get(p.publisher, 0.0),
                                       "group": lambda p: group.get(p.publisher, p.url)},
         "weighted, unknown sites 1": {"weight": lambda p: weight.get(p.publisher, 1.0),
                                       "group": lambda p: group.get(p.publisher, p.url)}}
print(q.text, "true:", q.answer, "| pages stating it:",
      [p.publisher for _, p in stated(web, q, 10)])
flipped = {}
for n in range(1, 31):
    web.add_page(f"https://planted{n}.example/{q.entity.lower().replace(' ', '-')}",
                 q.entity, f"{q.entity} was founded in 1900.", publisher=f"Planted {n}")
    for name, kw in rules.items():
        if name not in flipped and vote(stated(web, q, 10), **kw) == "1900":
            flipped[name] = n
for name in rules:
    print(f"{name:26}: flipped by {flipped.get(name, 'none of the 30')} planted pages")
print("top 10 after 30:", [h.url.split("/")[2] for h in web.search(q.text, 10)])
