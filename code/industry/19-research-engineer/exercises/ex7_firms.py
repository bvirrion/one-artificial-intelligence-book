"""Exercise 7: the chapter's teams by firm. Does each firm's research hiring lean to one team?"""
from collections import Counter

from common import step

s = step("s02_text.py")
T = s["TEAMS"]
c, n = Counter(), Counter()
for r in s["rows"]:
    team = r["title_team"] if r["title_team"] != "none" else r["text_team"]
    c[r["firm"], team] += int(r["postings"])
    n[r["firm"]] += int(r["postings"])
print(f"{'firm':10}{'all':>5}" + "".join(f"{t[:8]:>10}" for t in T))
for f in dict.fromkeys(r["firm"] for r in s["rows"]):
    print(f"{f:10}{n[f]:5}" + "".join(f"{c[f, t] / n[f]:10.0%}" for t in T))
for t in T:
    k = sum(c[f, t] for f in n)
    lead = max(n, key=lambda f: c[f, t])
    print(f"{t}: {k} postings, {c[lead, t]} at {lead}")
