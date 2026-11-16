"""The shop's monitoring against a campaign of planted faults (chapter 13)."""
import functools

import lightgbm as lgb
import numpy as np
import pandas as pd
from lab.driftdetect import confusion
from lab.shopworld import CATEGORIES, features, inject, make_world
from scipy.stats import chi2, ks_2samp
from sklearn.metrics import roc_auc_score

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


CAMPAIGN_SEED = 14  # fresh: a new calendar, a new shop, new clean shops
SEED = 1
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
gain = model.booster_.feature_importance("gain")
USED = {c for c, g in zip(X.columns, gain / gain.sum(), strict=True) if g >= 0.01}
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


NUM = ["amount", "n_items", "account_age_days", "card_age_days", "hour_local", "coupon"]
CAT = ["device", "category"]
CONTINUOUS = ["amount", "account_age_days", "card_age_days"]  # KS; the rest chi-square
DAYS_ = np.arange(150, DAYS)
REVIEW, REVIEW_DAYS, EPS = 0.05, 2, 1e-4


def schema(s):
    """Chapter 4's contract: the share of a day's rows with a null, an unknown category,
    an amount over $2,000 or a negative age."""
    bad = (s[NUM].isna().any(axis=1) | ~s.category.isin(CATEGORIES) | (s.amount > 2_000)
           | (s.account_age_days < 0) | (s.card_age_days < 0))
    return bad.groupby(s.day.to_numpy()).mean().reindex(DAYS_)


def parity(s, h, n=100, seed=0):
    """Chapter 3's parity check: about 100 served orders a day recomputed from the
    warehouse; the share whose inputs differ."""
    pick = np.random.default_rng(seed).random(len(s)) < n / 760
    a, b = s.loc[pick, NUM + CAT], h.loc[pick, NUM + CAT]
    diff = ~((a == b) | (a.isna() & b.isna())).all(axis=1)
    return diff.groupby(s.day.to_numpy()[pick]).mean().reindex(DAYS_)


def counts(x, ref, kind, day):
    """Each day's counts per bin: the reference's deciles (ties merged, as chapter 7's
    PSI) or one bin per category, an unknown value in a bin of its own."""
    if kind == "cat":
        cats = {c: i for i, c in enumerate(sorted(set(x[ref])))}
        code, k = np.array([cats.get(v, len(cats)) for v in x]), len(cats) + 1
    else:
        edges = np.unique(np.quantile(x[ref], np.linspace(0, 1, 11)[1:-1]))
        code, k = np.searchsorted(edges, x, side="left"), len(edges) + 2  # NaN: last
    c = np.bincount((day - 150) * k + code, minlength=len(DAYS_) * k)
    return c.reshape(len(DAYS_), k).astype(float), np.bincount(code[ref], minlength=k)


def drift(s, score):
    """Per day: the PSI of the score, the largest PSI of the inputs, and the smallest
    p-value of a test per input (KS or chi-square) times their number (Holm's first
    step: does any test reject?)."""
    d = s.day.to_numpy()
    ref = (d >= 150) & (d <= 209)
    cols = {"score": (score, "num"), **{c: (s[c].to_numpy(float), "num") for c in NUM},
            **{c: (s[c].astype(str).to_numpy(), "cat") for c in CAT}}
    psis, pvals = [], []
    for c, (x, kind) in cols.items():
        b, a = counts(x, ref, kind, d)
        sa = np.maximum(a / a.sum(), EPS)
        sb = np.maximum(b / np.maximum(b.sum(1, keepdims=True), 1), EPS)
        psis.append(((sb - sa) * np.log(sb / sa)).sum(1))
        if c in CONTINUOUS:
            xr = x[ref][::4]
            pvals.append([ks_2samp(xr, x[d == k], method="asymp").pvalue
                          if k >= FIRST else 1.0 for k in DAYS_])
        elif c != "score":  # chi-square of the reference's counts against the day's
            tot, na, nb = a + b, a.sum(), b.sum(1, keepdims=True)
            live = tot > 0
            ea, eb = tot * na / (na + nb), tot * nb / (na + nb)
            stat = np.where(live, (a - ea) ** 2 / np.where(live, ea, 1)
                            + (b - eb) ** 2 / np.where(live, eb, 1), 0).sum(1)
            pvals.append(chi2.sf(stat, live.sum(1) - 1))
    pmin = np.min(pvals, axis=0)
    used = [p for c, p in zip(cols, psis, strict=True) if c in USED]
    return pd.DataFrame({"psi_score": psis[0], "psi_inputs": np.max(psis[1:], axis=0),
                         "psi_used": np.max(used, axis=0),
                         "tests": np.minimum(1, len(pvals) * pmin)}, index=DAYS_)


def labelled(s, h, score):
    """Per day, from the labels: black-box shift estimation's fraud rate on the trailing
    week; the fraud share of the trailing week's reviewed orders, known two days late
    (chapter 8's proxy); and the AUC on the orders 31 to 37 days old, with the
    chargebacks known by then (chapter 8's matured labels)."""
    d, y, known = s.day.to_numpy(), h.is_fraud.to_numpy() == 1, h.label_day.to_numpy()
    block, ref = score >= t, (d >= 150) & (d <= 209)
    C = confusion(block[ref].astype(int), y[ref].astype(int))
    blocked = np.r_[0, np.cumsum(np.bincount(d - 150, weights=block, minlength=180))]
    orders = np.r_[0, np.cumsum(np.bincount(d - 150, minlength=180))]
    rev = ~block & (score >= REVIEW)
    g = pd.DataFrame({"f": y[rev], "n": 1}).groupby(d[rev]).sum()
    g = g.reindex(DAYS_, fill_value=0)
    week = g.rolling(7).sum()
    proxy = (week.f / week.n).shift(REVIEW_DAYS)
    i = DAYS_ - 150 + 1
    j = np.maximum(i - 7, 0)
    q = (blocked[i] - blocked[j]) / (orders[i] - orders[j])
    w = np.linalg.solve(C, np.vstack([1 - q, q]))  # one estimate a day
    matured = [roc_auc_score(y[m] & (known[m] <= k), score[m]) if k - 37 >= 150
               else np.nan for k in DAYS_ for m in [(d >= k - 37) & (d <= k - 31)]]
    return pd.DataFrame({"bbse": w[1] * C.sum(axis=0)[1], "proxy": proxy.to_numpy(),
                         "matured": matured}, index=DAYS_)


def two_sample(s, Xs, seed=0):
    """Weekly: a classifier told the trailing week's orders from as many orders of the
    four weeks before it (chapter 7's test, on a moving reference: the accounts age);
    the z of its held-out AUC under the Mann-Whitney null."""
    d = s.day.to_numpy()
    rng, out = np.random.default_rng(seed), pd.Series(np.nan, index=DAYS_)
    for k in range(FIRST + 6, DAYS, 7):
        cur = np.flatnonzero((d > k - 7) & (d <= k))
        ref = np.flatnonzero((d > k - 35) & (d <= k - 7))
        idx = np.r_[rng.choice(ref, len(cur), replace=False), cur]
        lab = np.r_[np.zeros(len(cur)), np.ones(len(cur))]
        fit = rng.random(len(idx)) < 0.5
        clf = lgb.LGBMClassifier(**{**PARAMS, "n_estimators": 30, "num_leaves": 15})
        clf.fit(Xs.iloc[idx[fit]], lab[fit])
        auc = roc_auc_score(lab[~fit], clf.predict_proba(Xs.iloc[idx[~fit]])[:, 1])
        n0, n1 = (lab[~fit] == 0).sum(), (lab[~fit] == 1).sum()
        out[k] = (auc - 0.5) / np.sqrt((n0 + n1 + 1) / (12 * n0 * n1))
    return out


def band(v, ref, z=3.0):
    """Outside the reference days' mean by more than z standard deviations."""
    return (v - ref.mean()).abs() > z * ref.std()


RULES = {  # each detector fires when its daily (or weekly) value
    "schema": lambda v, r: v > 0.005,     # breaks the contract on 0.5 % of rows
    "parity": lambda v, r: v > 0.02,      # differs on more than 2 % of the sample
    "psi_score": lambda v, r: v > 0.2,    # chapter 7's rule of thumb
    "psi_inputs": lambda v, r: v > 0.2,
    "psi_used": lambda v, r: v > 0.2,     # the inputs with 1 % of the model's gain
    "tests": lambda v, r: v < 0.01,       # some input's test rejects at 1 %
    "classifier": lambda v, r: v > 3.09,  # one-sided 0.1 %
    "bbse": band, "proxy": band, "matured": band,
}


def detectors(run_):
    """Every detector's value on every day, and whether it fires on days 210-329."""
    s, h, Xs, score = run_
    v = drift(s, score).join(labelled(s, h, score))
    v["schema"], v["parity"] = schema(s), parity(s, h)
    v["classifier"] = two_sample(s, Xs)
    fire = {k: rule(v[k], v[k].loc[150:209].dropna()) & v[k].notna()
            for k, rule in RULES.items()}
    return v, pd.DataFrame(fire).loc[FIRST:LAST]


runs = {f: replay(*run(f, SEED)) for f in [None, *FAULTS]}
found = {f: detectors(r) for f, r in runs.items()}
fires = {f: v_f[1] for f, v_f in found.items()}


def delays(fire, start):
    """Days from the start to each detector's first firing day (None: never)."""
    after = fire.loc[start:]
    return {k: int(after[k].idxmax() - start) if after[k].any() else None
            for k in RULES}


DELAY = {f: delays(fires[f], START[f]) for f in FAULTS}
print("days from the fault's start to each detector's first firing (- never)")
print("fault             budget " + " ".join(f"{k[:5]:>5s}" for k in RULES))
for f, row in DELAY.items():
    print(f"  {f:17s} {str(BUDGET[f] if BUDGET[f] is not None else '-'):>4s} "
          + " ".join(f"{'-' if v is None else v:>5}" for v in row.values()))
CLEAN_SEEDS = range(11, 17)


def pages(fire):
    """A page is a firing day after a quiet one (chapter 8)."""
    return fire & ~fire.shift(1, fill_value=False)


found_clean = [detectors(replay(*run(None, seed))) for seed in CLEAN_SEEDS]
clean = [c[1] for c in found_clean]
weeks = len(CLEAN_SEEDS) * (LAST - FIRST + 1) / 7
FALSE = {k: sum(pages(c[k]).sum() for c in clean) / weeks for k in RULES}
SHARE = {k: np.mean([c[k].mean() for c in clean]) for k in RULES}
CHANCE = 0.10  # a detection is no better than chance if the detector, on clean days,
# fires within the budget at least one time in ten by itself


def real(f, k):
    """Did detector k catch fault f within its budget, better than chance?"""
    d, b = DELAY[f][k], BUDGET[f]
    return d is not None and d <= b and 1 - (1 - SHARE[k]) ** (b + 1) < CHANCE


quiet = [k for k in RULES if DELAY["harmless"][k] is None]  # never page on it
covers = {k: {f for f in FAULTS if BUDGET[f] is not None and real(f, k)} for k in quiet}
chosen, left = [], set().union(*covers.values())
while left:  # greedy: the most faults still uncovered, then the fewest false pages
    k = max(quiet, key=lambda k: (len(covers[k] & left), -FALSE[k]))
    chosen.append(k)
    left -= covers[k]
delay = {f: min((DELAY[f][k] for k in chosen if DELAY[f][k] is not None), default=None)
         for f in FAULTS}
false = sum(FALSE[k] for k in chosen)
verdict, why = accept(delay, delay["harmless"] is not None, false)
print(f"psi_used watches every input but {', '.join(sorted(set(X.columns) - USED))}")
print(f"quiet on the harmless change: {', '.join(quiet)}")
print(f"chosen, in order: {', '.join(chosen)}; {false:.2f} false pages a week")
print("the set's delay, days:")
for f, d in delay.items():
    print(f"  {f:17s} {'-' if d is None else d:>3}  budget {BUDGET[f]}")
print(verdict)
for reason in why:
    print("  " + reason)


def bbse_at(v, z):
    """BBSE firing with a band of z standard deviations instead of 3."""
    b = v["bbse"]
    return (band(b, b.loc[150:209].dropna(), z) & b.notna()).loc[FIRST:LAST]


def first(fire, start):
    after = fire.loc[start:]
    return int(after.idxmax() - start) if after.any() else None


for z in np.round(np.arange(3.0, 0.9, -0.25), 2):  # lower it until concept is seen
    tuned = {f: first(bbse_at(found[f][0], z), START[f]) for f in FAULTS}
    delay = {f: min([d for d in (tuned[f], DELAY[f]["psi_used"], DELAY[f]["schema"])
                     if d is not None], default=None) for f in FAULTS}
    false = (sum(FALSE[k] for k in ("psi_used", "schema"))
             + sum(pages(bbse_at(c[0], z)).sum() for c in found_clean) / weeks)
    verdict, why = accept(delay, delay["harmless"] is not None, false)
    print(f"bbse band {z}: concept {delay['concept']} days, {false:.2f} false pages "
          f"a week; {verdict}")
    for reason in why:
        print("  " + reason)
    if delay["concept"] is not None and delay["concept"] <= BUDGET["concept"]:
        break
z = 2.75  # the bbse band tuned on the first campaign
tuned = {f: first(bbse_at(found[f][0], z), START[f]) for f in FAULTS}
false = sum(pages(bbse_at(c[0], z)).sum() for c in found_clean) / weeks
print(f"the first campaign's set and band on fresh seeds: bbse {false:.2f} false")
print(f"pages a week; concept {tuned['concept']}, ring {tuned['ring']}, "
      f"label {tuned['label']} days")
