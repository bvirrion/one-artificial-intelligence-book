"""Exercise 4: five role families at a budget of 160 hours: the greedy plan cut at four projects
against the best plan, by the weight of the family's lines each covers."""
from common import step

s3, s5, s6 = step("s03_target.py"), step("s05_greedy.py"), step("s06_budget.py")
FAMILIES = ["research scientist", "research engineer", "infrastructure and systems",
            "applied AI and data science", "software engineering"]
for fam in FAMILIES:
    _, lines = s3["target"](fam)
    total = sum(lines.values())
    g = s5["greedy"](lines)[0][:4]
    gw = sum(w for k, w in lines.items() if any(s6["covers"](p, k) for p in g)) / total
    print(f"{fam:28} {len(lines):2} lines; greedy {gw:4.0%}  best {s6['best'](lines, 160)[1] / total:4.0%}")
