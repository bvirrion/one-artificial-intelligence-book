import random
from statistics import mean

from lab.evalstats import mean_ci
from traffic import FAMILIES, serve, week

convs = week()
right = [r.strip() == c.answer for c, r in zip(convs, serve("B", convs), strict=True)]
groups = {f: [i for i, c in enumerate(convs) if c.family == f] for f in FAMILIES}
share = {f: len(g) / len(convs) for f, g in groups.items()}
rng, BUDGET = random.Random(0), 360  # conversations a reviewer can grade this week


def draw(stratified):
    """One review sample: each family's interval width, and the overall estimate's."""
    if stratified:
        picked = {f: rng.sample(g, BUDGET // 6) for f, g in groups.items()}
    else:
        sample = rng.sample(range(len(convs)), BUDGET)
        picked = {f: [i for i in sample if convs[i].family == f] for f in FAMILIES}
    ivs = {f: mean_ci([right[i] for i in ids]) for f, ids in picked.items()}
    est = sum(share[f] * ivs[f].estimate for f in FAMILIES)
    se = sum((share[f] * ivs[f].se) ** 2 for f in FAMILIES) ** 0.5
    return {f: iv.high - iv.low for f, iv in ivs.items()}, 2 * 1.96 * se, est


truth = mean(right)  # known here because we made the traffic; never known in production
print(f"B on all {len(convs)} conversations: {truth:.3f}")
print("family         share   width: uniform  stratified")
runs = {s: [draw(s) for _ in range(300)] for s in (False, True)}
for f in FAMILIES:
    u, s = (mean(w[f] for w, _, _ in runs[k]) for k in (False, True))
    print(f"{f:<13} {share[f]:>6.3f}  {u:>15.3f}  {s:>10.3f}")
for k, name in ((False, "uniform"), (True, "stratified")):
    print(f"overall, {name:<10}  width {mean(w for _, w, _ in runs[k]):.3f}  "
          f"spread of the estimate {mean((e - truth) ** 2 for *_, e in runs[k]) ** .5:.3f}")
