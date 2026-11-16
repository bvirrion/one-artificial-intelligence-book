import lightgbm as lgb
import numpy as np
from lab.shopworld import features, make_world

PARAMS = dict(n_estimators=100, learning_rate=0.1, num_leaves=31, max_bin=63, n_jobs=1,
              deterministic=True, force_col_wise=True, verbose=-1, random_state=0)
GRID = np.round(np.arange(0.02, 0.91, 0.02), 2)

w = make_world(seed=0, knobs={"drift": 0.0})  # generated: the regions are made up
o = w.orders
y, amount = o.is_fraud.to_numpy() == 1, o.amount.to_numpy()
day, region = o.day.to_numpy(), o.region.to_numpy()
train, val, test = day < 180, (day >= 180) & (day < 270), day >= 270
X = features(o)
model = lgb.LGBMClassifier(**PARAMS).fit(X[train], y[train])
p = model.predict_proba(X)[:, 1]


def cost(block, rows):
    """Chapter 1's cost per 1,000 orders: $25 a good order blocked, amount + $15 a
    fraud passed."""
    lost = 25 * (block & ~y & rows).sum() + ((amount + 15) * (~block & y & rows)).sum()
    return 1000 * lost / rows.sum()


t = float(min(GRID, key=lambda g: cost(p >= g, val)))
block = p >= t


def rates(block, rows):
    """What the decisions do to one group: block rate, false-positive rate (good
    orders blocked), true-positive rate (frauds blocked), precision, and the mean
    score minus the fraud rate (calibration in the large)."""
    b, f, s = block[rows], y[rows], p[rows]
    return np.array([b.mean(), b[~f].mean(), b[f].mean(), f[b].mean() if b.any() else 0,
                     s.mean() - f.mean()])


def interval(block, rows, n=200, seed=0):
    """Each rate with a 95 % bootstrap interval over the group's orders."""
    idx, rng = np.flatnonzero(rows), np.random.default_rng(seed)
    draws = []
    for _ in range(n):
        pick = np.zeros(len(rows), int)
        np.add.at(pick, rng.choice(idx, len(idx)), 1)
        b, f, s = np.repeat(block, pick), np.repeat(y, pick), np.repeat(p, pick)
        draws.append([b.mean(), b[~f].mean(), b[f].mean(), f[b].mean(),
                      s.mean() - f.mean()])
    return rates(block, rows), np.percentile(draws, [2.5, 97.5], axis=0)


NAMES = ["block rate", "FPR", "TPR", "precision", "score - rate"]


def show(name, block):
    """One rule's rates by region on days 270-364, and its cost for both regions."""
    print(f"{name}: cost per 1,000 {cost(block, test):.0f}")
    print("  region  block rate     FPR     TPR  precision")
    for r in ("A", "B"):
        v = rates(block, test & (region == r))
        print(f"  {r:6s} {v[0]:10.2%} {v[1]:7.2%} {v[2]:7.1%} {v[3]:10.1%}")


def per_region(thresholds):
    """Block an order when its score reaches its region's threshold."""
    return p >= np.where(region == "A", thresholds["A"], thresholds["B"])


FINE = np.round(np.arange(0.01, 0.99, 0.005), 3)


def roc(rows):
    """FPR and TPR of every threshold of FINE on the given orders."""
    s, f = p[rows], y[rows]
    return (np.array([(s[~f] >= g).mean() for g in FINE]),
            np.array([(s[f] >= g).mean() for g in FINE]))


def odds_rule(rows=val):
    """Equalised odds at least cost: one region keeps a threshold; the other blocks with
    probability lam above a threshold on its own curve, so that its expected FPR and TPR
    land on the first region's point (a mix with blocking nothing)."""
    best = None
    for lead, other in (("A", "B"), ("B", "A")):
        (fl, tl), (fo, to) = roc(rows & (region == lead)), roc(rows & (region == other))
        for i, g in enumerate(FINE):
            if fl[i] == 0:
                continue
            above = to * fl[i] >= tl[i] * fo  # points on or above the ray through it
            if not above.any():
                continue
            j = np.flatnonzero(above)[0]  # the lowest such threshold: on the ray
            if fo[j] < fl[i]:
                continue  # the ray meets the curve before the point: out of reach
            lam = fl[i] / fo[j]
            rule = {lead: (g, 1.0), other: (FINE[j], lam)}
            c = expected_cost(rule, rows)
            if best is None or c < best[0]:
                best = (c, rule)
    return best[1]


def expected_cost(rule, rows):
    """Cost per 1,000 orders when region r blocks with probability lam above g."""
    lost = 0.0
    for r, (g, lam) in rule.items():
        m = rows & (region == r)
        flag = p >= g
        lost += lam * (25 * (flag & ~y & m).sum()
                       + ((amount + 15) * (~flag & y & m)).sum())
        lost += (1 - lam) * ((amount + 15) * (y & m)).sum()
    return 1000 * lost / rows.sum()


def randomised(rule, seed=0):
    """The rule applied: a flagged order of region r is blocked with probability lam."""
    u = np.random.default_rng(seed).random(len(p))
    out = np.zeros(len(p), bool)
    for r, (g, lam) in rule.items():
        out |= (region == r) & (p >= g) & (u < lam)
    return out



def gaps(block, n=200, seed=0):
    """Region B minus region A for each rate, with a 95 % bootstrap interval."""
    rng, out = np.random.default_rng(seed), []
    for _ in range(n):
        cells = []
        for r in ("A", "B"):
            idx = np.flatnonzero(test & (region == r))
            pick = rng.choice(idx, len(idx))
            b, f = block[pick], y[pick]
            cells.append([b.mean(), b[~f].mean(), b[f].mean(), f[b].mean()])
        out.append(np.subtract(*cells[::-1]))
    point = (rates(block, test & (region == "B"))[:4]
             - rates(block, test & (region == "A"))[:4])
    return point, np.percentile(out, [2.5, 97.5], axis=0)

share = block[val].mean()  # demographic parity: each region blocked at this rate
parity = {r: float(np.quantile(p[val & (region == r)], 1 - share)) for r in ("A", "B")}
odds = odds_rule()
rules = {"one threshold": block, "demographic parity": per_region(parity),
         "equalised odds": randomised(odds)}
print("AUDIT: order-risk model, generated shop, days 270-364, regions A and B")
n = {r: (test & (region == r)).sum() for r in ("A", "B")}
print(f"orders A {n['A']:,}, B {n['B']:,};"
      f" fraud rate A {y[test & (region == 'A')].mean():.2%}, "
      f"B {y[test & (region == 'B')].mean():.2%}")
print("rule                 cost   gap B - A [95 % interval]")
for name, b in rules.items():
    point, (lo, hi) = gaps(b)
    print(f"{name:19s} {cost(b, test):5.0f}   block rate {point[0]:+.2%} "
          f"[{lo[0]:+.2%}, {hi[0]:+.2%}]")
    for k, label in ((1, "FPR"), (2, "TPR"), (3, "precision")):
        print(f"{'':28s}{label:10s} {point[k]:+.2%} [{lo[k]:+.2%}, {hi[k]:+.2%}]")
print("decision: keep one threshold; report the FPR gap (inside its interval) and the")
print("TPR and precision gaps (outside), which follow from the base rates;")
print("review in 90 days")
