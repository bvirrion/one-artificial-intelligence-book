"""Exercise 2: how far apart are the groups' requirement profiles? Half the sum of absolute
differences in the shares of postings naming each category, between 0 and the number of
categories over two."""
from common import step

s = step("s02_profiles.py")
groups, cats, share = s["groups"], s["cats"], s["share"]


def dist(a, b):
    return sum(abs(share[a, c] - share[b, c]) for c in cats) / 100 / 2


print(f"{'':12}" + "".join(f"{s['SHORT'][g]:>10}" for g in groups))
for a in groups:
    print(f"{s['SHORT'][a]:12}" + "".join(f"{dist(a, b):10.2f}" for b in groups))
for target in ("research", "software engineering"):
    near = min((g for g in groups[:5]), key=lambda g: dist(g, target))
    print(f"nearest applied sub-family to {target}: {near} ({dist(near, target):.2f})")
