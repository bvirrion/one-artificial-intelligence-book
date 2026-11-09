import random
from collections import defaultdict

from project import run, wilson

# Version 1's report, the run of s11. Each clause with its count and two 95% intervals: over
# prompts (Wilson), and over wordings, resampling whole wordings 2,000 times. Then each clause
# by turn, and the spread between two seeds.
m = run("rlvr")["suite"]
by = defaultdict(lambda: defaultdict(list))
for family, wording, passed, held in m["items"]:
    for c in held:
        by[c][family, wording].append(c in passed)
rng = random.Random(0)
print("clause  prompts  rate   over prompts   wordings   over wordings")
for c in "TRWFV":
    n, rate, k = m[c]
    lo, hi = wilson(k, n)
    w = [sum(v) / len(v) for v in by[c].values()]
    boot = sorted(sum(rng.choices(w, k=len(w))) / len(w) for _ in range(2000))
    print(f"{c:<8}{n:>7}{rate:>6.2f}   [{lo:.2f}, {hi:.2f}]{len(w):>11}   [{boot[50]:.2f}, "
          f"{boot[1949]:.2f}]")
turns = run("rlvr")["turns"]
print("prompts per turn:", ", ".join(f"{c} {turns['1'][c][0]}" for c in "TRWFV"))
print("turn " + "".join(f"{c:>6}" for c in "TRWFV") + "    all")
for t, row in turns.items():
    print(f"{t:<5}" + "".join(f"{row[c][1]:>6.2f}" for c in "TRWFV")
          + f"{row['all'][1]:>7.2f}")
a, b = run("sft-wide")["suite"], run("sft-wide-s2")["suite"]
print("two seeds of s08's run:",
      ", ".join(f"{c} {a[c][1]:.2f}/{b[c][1]:.2f}" for c in "TRWFV"),
      "| small sums", f"{a['by_family']['add']:.2f}/{b['by_family']['add']:.2f}")
