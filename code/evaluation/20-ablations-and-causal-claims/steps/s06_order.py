import itertools
from statistics import mean

from ablate import BARE, PARTS, runs

score = {}
for bits in itertools.product((0, 1), repeat=4):  # the factorial's 16 means
    score[bits] = mean(runs({**BARE, **dict(zip(PARTS, bits, strict=True))}))
added = {p: [] for p in PARTS}
for order in itertools.permutations(range(4)):  # the 24 orders of adding the parts
    on = [0, 0, 0, 0]
    for i in order:
        before = score[tuple(on)]
        on[i] = 1
        added[PARTS[i]].append(score[tuple(on)] - before)
print(f"{'part':<10}{'smallest':>9}{'largest':>9}{'mean of 24':>12}")
for p in PARTS:
    print(f"{p:<10}{min(added[p]):>+9.2f}{max(added[p]):>+9.2f}{mean(added[p]):>+12.2f}")
print(f"the means add up to {sum(mean(v) for v in added.values()):+.2f}, the full gain")
