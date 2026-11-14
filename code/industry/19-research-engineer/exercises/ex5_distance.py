"""Exercise 5: cosine distance between the teams' keyword profiles (listing 3). Which teams are
near each other, and which stands apart?"""
import math

from common import step

s = step("s03_teams.py")
T, share = s["TEAMS"], s["share"]
keys = sorted({k for _, k in share})


def dist(a, b):
    u = [share.get((a, k), 0) for k in keys]
    v = [share.get((b, k), 0) for k in keys]
    dot = sum(x * y for x, y in zip(u, v, strict=True))
    return 1 - dot / math.sqrt(sum(x * x for x in u) * sum(y * y for y in v))


print(f"{'':16}" + "".join(f"{t[:8]:>10}" for t in T))
for a in T:
    print(f"{a:16}" + "".join(f"{dist(a, b):10.2f}" for b in T))
for a in T:
    near = min((b for b in T if b != a), key=lambda b: dist(a, b))
    print(f"{a}: nearest {near} ({dist(a, near):.2f})")
