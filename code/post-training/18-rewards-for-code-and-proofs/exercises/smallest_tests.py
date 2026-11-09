"""Weekend problem: the smallest set of test inputs that every one of six wrong programs fails and the
correct one passes; then how many of all wrong programs of at most five instructions survive it."""
from collections import Counter
from itertools import combinations

from lab import tinycode as tc

BAD = ["4", "x0mx+", "x-0m-2*", "xx*", "x2+", "xxx**"]
XS = list(tc.INPUTS)


def mask(program):
    return sum(1 << i for i, x in enumerate(XS) if tc.passes("dbl", program, x))


print("program   right on")
for p in BAD:
    print(f"{p:8}  {[x for x in XS if tc.passes('dbl', p, x)]}")
bad = [mask(p) for p in BAD]
for size in range(1, 4):
    sets = [s for s in combinations(range(len(XS)), size)
            if all(any(not m >> i & 1 for i in s) for m in bad)]
    if sets:
        break
print(f"smallest adequate set: {size} tests; {len(sets)} such sets, e.g. {[XS[i] for i in sets[0]]}")
every = [mask(p) for n in range(1, 6) for p in tc.programs(n)]
wrong = Counter(m for m in every if m != (1 << len(XS)) - 1)  # programs grouped by where they are right


def survivors(s):
    want = sum(1 << i for i in s)
    return sum(n for m, n in wrong.items() if m & want == want)


best = min(sets, key=survivors)
print(f"of {sum(wrong.values()):,} wrong programs of at most 5 instructions, the best of those sets lets"
      f" {survivors(best)} through: {[XS[i] for i in best]}; the worst {max(map(survivors, sets))}")
for size in range(1, 4):
    least = min(survivors(s) for s in combinations(range(len(XS)), size))
    print(f"best set of {size} tests against all of them: {least} wrong programs pass")
print(f"{len(wrong):,} different patterns of right and wrong inputs among them")
