"""The shop's monitoring against a campaign of planted faults (chapter 13)."""
import functools

import lightgbm as lgb
import numpy as np
from lab.shopworld import features, inject, make_world

BUDGET = {  # fault: days after its start by which some page must have fired
    "covariate": 14, "label": 7, "concept": 14,      # three kinds of shift
    "cents": 1, "renamed_category": 1,               # four upstream bugs
    "null_feature": 1, "dropped_join": 1,
    "stale_store": 1, "ring": 3, "bot_burst": 1, "slow_dependency": 1,
    "harmless": None,                                  # must never page
}
FALSE_PER_WEEK = 1.0  # pages a clean week, for the whole set of detectors


def accept(delay, harmless_paged, false_per_week):
    """The verdict and its reasons. `delay` maps each fault to the days from its start
    to the set's first page (None if no page came)."""
    reasons = []
    for fault, budget in BUDGET.items():
        if budget is None:
            continue
        d = delay.get(fault)
        if d is None or d > budget:
            reasons.append(f"{fault}: {'missed' if d is None else f'{d} days'}, "
                           f"budget {budget}")
    if harmless_paged:
        reasons.append("the harmless change paged")
    if false_per_week > FALSE_PER_WEEK:
        reasons.append(f"{false_per_week:.2f} false pages a week, "
                       f"budget {FALSE_PER_WEEK}")
    return ("PASS" if not reasons else "FAIL"), reasons


CAMPAIGN_SEED = 13
FIRST, LAST = 210, 329  # the replayed days; 150-209 are the reference


def stale(o, start):
    """The account store stops refreshing: ages freeze at their value on `start`, and
    accounts or cards created since are unknown (-1)."""
    out = o.copy()
    m = out.day >= start
    for c in ("account_age_days", "card_age_days"):
        v = out.loc[m, c] - (out.loc[m, "day"] - start)
        out.loc[m, c] = np.where(v < 0, -1.0, v)
    return out


def slow(o, start, days=2, share=0.4, seed=0):
    """A slow dependency: for two days 40 % of the store's reads miss their deadline,
    and the service fills the ages with 0, a brand-new account and card (chapter 10)."""
    out = o.copy()
    hit = (out.day >= start) & (out.day < start + days)
    hit &= np.random.default_rng(seed).random(len(out)) < share
    out.loc[hit, ["account_age_days", "card_age_days"]] = 0.0
    return out


FAULTS = {  # fault: (where it happens, lab knob or fault, strength, days it lasts)
    "covariate": ("world", "covariate", 1.0, None),
    "label": ("world", "label", 2.0, None),
    "concept": ("world", "concept", 1.0, None),
    "cents": ("source", "cents", None, None),
    "renamed_category": ("source", "renamed_category", None, None),
    "null_feature": ("serving", "null_feature", None, None),
    "dropped_join": ("serving", "dropped_join", None, None),
    "stale_store": ("serving", stale, None, None),
    "ring": ("world", "ring", 1.0, 14),
    "bot_burst": ("world", "card_testing", None, 3),
    "slow_dependency": ("serving", slow, None, 2),
    "harmless": ("world", "harmless", 1.0, None),
}
rng = np.random.default_rng(CAMPAIGN_SEED)
START = dict(zip(FAULTS, rng.integers(225, 286, len(FAULTS)).tolist(), strict=True))
PARAMS = dict(n_estimators=100, learning_rate=0.1, num_leaves=31, max_bin=63, n_jobs=1,
              deterministic=True, force_col_wise=True, verbose=-1, random_state=0)
GRID = np.round(np.arange(0.02, 0.91, 0.02), 2)
DAYS = LAST + 1


def cost(block, y, amount):
    """Chapter 1's cost: $25 a good order blocked, amount + $15 a fraud passed."""
    return 25 * (block & ~y).sum() + ((amount + 15) * (~block & y)).sum()


base = make_world(seed=0, days=DAYS, knobs={"drift": 0})  # the generated shop
o = base.orders
X = features(o)
train, ref = (o.day < 150).to_numpy(), o.day.between(150, 209).to_numpy()
model = lgb.LGBMClassifier(**PARAMS).fit(X[train], o.is_fraud[train])
p = model.predict_proba(X[ref])[:, 1]
y, amount = o.is_fraud.to_numpy()[ref] == 1, o.amount.to_numpy()[ref]
t = float(min(GRID, key=lambda g: cost(p >= g, y, amount)))


@functools.lru_cache(maxsize=1)
def shop(seed):
    """Another clean shop, made once."""
    return make_world(seed=seed, days=DAYS, knobs={"drift": 0})


def run(fault, seed=0):
    """What the service is served and what the warehouse holds, with one fault planted.
    A world fault changes the shop itself; a source fault reaches both; a serving fault
    reaches only the service."""
    world = base if seed == 0 else shop(seed)
    if fault is None:
        return world.orders, world.orders
    where, how, s, days = FAULTS[fault]
    start = START[fault]
    if where == "world":
        knob = {"label": (start, s), "ring": (start, days, s),
                "card_testing": (start, days)}.get(how, (start, s))
        orders = make_world(seed=seed, days=DAYS, knobs={"drift": 0, how: knob}).orders
        return orders, orders
    o = world.orders
    bad = how(o, start) if callable(how) else inject(o, how, start)
    return bad, (bad if where == "source" else world.orders)


def replay(served, house):
    """Days 150-329 as the service scored them: its inputs, the warehouse's rows and
    the scores."""
    keep = (served.day >= 150).to_numpy()
    s = served[keep].reset_index(drop=True)
    h = house[(house.day >= 150).to_numpy()].reset_index(drop=True)
    Xs = features(s)
    return s, h, Xs, model.predict_proba(Xs)[:, 1]


runs = {f: replay(*run(f)) for f in [None, *FAULTS]}
print(f"threshold {t}; a fault's days (two weeks at most) against the two before")
print("fault              start  block rate        mean score")
for f, (s, _, _, score) in runs.items():
    d, st = s.day.to_numpy(), START.get(f, 270)
    span = (FAULTS[f][3] if f else None) or 14
    before, after = (d >= st - 14) & (d < st), (d >= st) & (d < st + span)
    print(f"  {f or 'clean':17s} {st:5d}  {np.mean(score[before] >= t):6.2%} -> "
          f"{np.mean(score[after] >= t):6.2%}  {score[before].mean():.4f} -> "
          f"{score[after].mean():.4f}")
