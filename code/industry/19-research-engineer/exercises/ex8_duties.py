"""Exercise 8: which duties separate the three largest teams? For each verb, the spread between
the highest and lowest share among post-training, infrastructure and safety."""
from common import step

s = step("s06_duties.py")
big = ["post-training", "infrastructure", "safety"]
spread = []
for v in s["verbs"]:
    sh = {t: s["share"][t, v] for t in big}
    hi, lo = max(sh, key=sh.get), min(sh, key=sh.get)
    spread.append((sh[hi] - sh[lo], v, hi, sh[hi], lo, sh[lo]))
for d, v, hi, a, lo, b in sorted(spread, reverse=True):
    print(f"{v:16} {d:5.0%}  highest {hi} {a:.0%}, lowest {lo} {b:.0%}")
