"""Exercise 6: how far apart are the technical families? Each family's profile is the share of
its postings naming each keyword in their qualifications; distance is one minus the cosine."""
import math

from common import step

s = step("s03_words.py")
KEYS = sorted({r["keyword"] for r in s["kw"]})


def profile(x):
    n = s["total"](s["fam"], family=x)
    return [s["total"](s["kw"], family=x, keyword=k, where="qualifications") / n for k in KEYS]


def dist(a, b):
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    return 1 - dot / math.sqrt(sum(x * x for x in a) * sum(y * y for y in b))


prof = {x: profile(x) for x in s["TECH"]}
short = ["res.sci", "res.eng", "infra", "softw", "applied"]
print(f"{'':10}" + "".join(f"{h:>9}" for h in short))
for x, h in zip(s["TECH"], short, strict=True):
    print(f"{h:10}" + "".join(f"{dist(prof[x], prof[y]):9.2f}" for y in s["TECH"]))
for x in s["TECH"]:
    near = min((y for y in s["TECH"] if y != x), key=lambda y: dist(prof[x], prof[y]))
    print(f"nearest to {x}: {near} ({dist(prof[x], prof[near]):.2f})")
