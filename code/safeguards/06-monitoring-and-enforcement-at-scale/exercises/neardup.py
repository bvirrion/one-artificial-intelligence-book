"""Exercise 6: linking accounts that sent at least two identical requests for the code (exact duplicates, the limit of
near-duplicate search): the groups, and the honest accounts in each actor's group."""
from collections import Counter, defaultdict

from common import setup

tr, sig, flag = setup()
own = tr.owner()
asks = defaultdict(set)
for i in (sig["code"]).nonzero()[0]:  # flagged requests only: what a detector sees
    asks[int(tr.account[i])].add(int(tr.text[i]))
by_text = defaultdict(set)
for a, texts in asks.items():
    for t in texts:
        by_text[t].add(a)
pairs = Counter()
for accs in by_text.values():
    accs = sorted(accs)
    for x in range(len(accs)):
        for y in range(x + 1, len(accs)):
            pairs[accs[x], accs[y]] += 1
parent = {}


def find(x):
    parent.setdefault(x, x)
    while parent[x] != x:
        x = parent[x]
    return x


for (x, y), k in pairs.items():
    if k >= 2:
        parent[find(y)] = find(x)
groups = defaultdict(list)
for a in asks:
    groups[find(a)].append(a)
for members in sorted(groups.values(), key=len, reverse=True)[:4]:
    who = Counter(tr.actors[own[a]].name if own[a] >= 0 else "honest" for a in members)
    print(f"group of {len(members):>3}: {dict(who)}")
