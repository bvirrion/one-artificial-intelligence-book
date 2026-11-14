"""Exercise 7: a rule that also guards each family: ship B if the suite gains 0.01 and no family loses
more than 0.02. How often does it ship on twenty draws, and which family blocks it?"""
from collections import Counter

from _pairs import per_task, versions
from lab.tasks import FAMILIES

a, b = versions()
pa, pb = per_task(a), per_task(b)
ships, blockers = 0, Counter()
for i in range(0, 12000, 600):
    da = {f: [s for fam, s in pa[i:i + 600] if fam == f] for f in FAMILIES}
    db = {f: [s for fam, s in pb[i:i + 600] if fam == f] for f in FAMILIES}
    total = sum(s for _, s in pb[i:i + 600]) / 600 - sum(s for _, s in pa[i:i + 600]) / 600
    falls = [f for f in FAMILIES if sum(db[f]) / len(db[f]) - sum(da[f]) / len(da[f]) < -0.02]
    blockers.update(falls)
    ships += total >= 0.01 and not falls
print(f"ships B on {ships} draws of 20")
print("draws on which each family fell by more than 0.02:", dict(blockers))
