"""Exercise 6: at n=6, k=0.1, how much of the validation loss comes from each kind of position?"""
import math
from collections import Counter

from counting import fit, load

train, val, alphabet = load()
v, k = len(alphabet), 0.1
for n in (3, 5, 6, 8):
    table, totals = fit(train, n)
    empty = Counter()
    groups = {"new context": [0, 0.0], "known context, new next": [0, 0.0], "both known": [0, 0.0]}
    for i in range(n - 1, len(val)):
        c = val[i - n + 1 : i]
        seen = table.get(c, empty)[val[i]]
        name = "new context" if c not in table else ("known context, new next" if seen == 0 else "both known")
        groups[name][0] += 1
        groups[name][1] -= math.log((seen + k) / (totals.get(c, 0) + k * v))
    m = len(val) - n + 1
    print(f"n={n}")
    for name, (count, loss) in groups.items():
        share = loss / sum(g[1] for g in groups.values())
        mean = loss / max(count, 1)
        print(f"  {name:24} {count / m:6.3f} of positions, mean loss {mean:6.3f}, share of total {share:.3f}")
