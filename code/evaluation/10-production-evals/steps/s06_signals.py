from statistics import correlation

from signals import outcomes
from traffic import FAMILIES, week

convs = week()
rows = outcomes("B", convs)
print("family        wrong  retried  edited  accepted   retries per wrong reply")
wrong, retried = [], []
for f in FAMILIES:
    mine = [o for c, o in zip(convs, rows, strict=True) if c.family == f]
    w = sum(not r for r, _ in mine) / len(mine)
    rates = [sum(a == k for _, a in mine) / len(mine) for k in ("retry", "edit", "accept")]
    wrong.append(w)
    retried.append(rates[0])
    print(f"{f:<13} {w:.3f}  {rates[0]:>7.3f}  {rates[1]:>6.3f}  {rates[2]:>8.3f}  "
          f"{rates[0] / w:>22.2f}")
print("correlation of wrong and retried over the six families:",
      f"{correlation(wrong, retried):.2f}")
