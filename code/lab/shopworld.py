"""The generated shop of Book 15: orders, fraud, late chargebacks, and the scenarios that break models.

Nothing here is fitted to a real shop. A seeded program draws a year (or more) of orders placed by generated users,
mixed with fraud: stolen cards used in short bursts, on new accounts or on taken-over ones. The shop learns that an
order was fraud only when the chargeback arrives, days or weeks later. Every knob that plants a defect is off unless
asked for, except a slow drift of the fraudsters' tactics and the December season, which a real year would have.

    from lab.shopworld import make_world, features
    w = make_world(seed=0)                     # 365 days, about 260,000 orders, about 2 % fraud
    X, y = features(w.orders), w.orders.is_fraud
    known = w.labels_known_at(200)             # what the shop knows at the end of day 199

The causal structure is chosen so each shift is the kind its name says. Each order's device and region are drawn
first; whether it is fraud depends only on them (a relative risk each) and on the day's base rate; every other
column is drawn given device, region and class. So moving the device mix (`covariate`) leaves p(fraud | columns)
unchanged, multiplying the base rate (`label`) leaves p(columns | fraud) unchanged, and changing the fraud profile
(`concept`) changes p(fraud | columns) while the columns' overall distribution barely moves.

Knobs (`make_world(knobs={...})`, merged into DEFAULT_KNOBS; a start is a day number):
    drift=s                 fraud tactics drift linearly over the run, strength s at the last day (default 0.5)
    holiday=h               December volume and gift-card mix (default 1.0; 0 switches it off)
    covariate=(start, s)    the device mix moves toward mobile and app from `start`
    harmless=(start, s)     the coupon rate rises; coupons are independent of fraud
    label=(start, k)        the fraud base rate is multiplied by k (a fraud wave with an unchanged profile)
    concept=(start, s)      fraud imitates good orders: fewer mismatched addresses, normal hours and amounts
    ring=(start, days, s)   a fraud ring: extra bursts sharing five devices and three postcodes
    card_testing=(start, days)   bursts of tiny orders that test stolen cards

Other generators of the same shop: `inject` (upstream data faults), `events` (the log the orders came from),
`demand_panel` (daily units per store and item), `promotion_panel` (weekly orders of markets that opted into a
promotion), `nudge_trial` (a randomised nudge to use a feature).

Times: `ts` is seconds since 2025-01-01 00:00 UTC. The shop keeps local time UTC-5 with no daylight saving
(OFFSET_HOURS); `day` and `hour_local` are local, so local midnight of day d is UTC 05:00 of day d. Day 0 is a
Wednesday. Book 15, Part I onwards; frozen when chapter 1's outputs were captured
(sources/production-ml/LAB_INTERFACE.md).
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

__all__ = ["OFFSET_HOURS", "DEVICES", "CATEGORIES", "REGIONS", "FEATURES", "DEFAULT_KNOBS", "World", "make_world",
           "features", "inject", "FAULTS", "events", "demand_panel", "promotion_panel", "nudge_trial", "weekday"]

OFFSET_HOURS = -5
DEVICES = ("app", "mobile", "desktop")
CATEGORIES = ("home", "fashion", "electronics", "digital", "grocery")
REGIONS = ("A", "B")
FEATURES = ["amount", "n_items", "account_age_days", "card_age_days", "new_device", "ship_bill_mismatch",
            "hour_local", "coupon", "device", "category", "region"]
DEFAULT_KNOBS = {"drift": 0.5, "holiday": 1.0}

BASE_RATE = 0.02                       # fraud orders per order, before the risks below
DEVICE_P = np.array([0.35, 0.30, 0.35])
DEVICE_RISK = np.array([0.6, 1.0, 1.5])
COV_SHIFT = np.array([0.15, 0.15, -0.30])                       # device mix per unit of `covariate`
REGION_P = np.array([0.6, 0.4])
REGION_RISK = np.array([1.0, 2.0])
WEEKLY = np.array([1.15, 1.05, 1.0, 1.0, 1.05, 0.85, 0.9])     # Monday .. Sunday
CAT_GOOD = np.array([0.25, 0.25, 0.15, 0.07, 0.28])
CAT_GOOD_DEC = np.array([0.20, 0.25, 0.20, 0.15, 0.20])
CAT_FRAUD = np.array([0.08, 0.12, 0.40, 0.30, 0.10])
CAT_FRAUD_DEC = np.array([0.05, 0.10, 0.35, 0.40, 0.10])
CAT_MU = np.array([3.6, 3.7, 4.6, 3.4, 3.2])                   # log amount by category
DEV_MU = np.array([-0.10, -0.15, 0.10])
CAT_ITEMS = np.array([0.8, 0.8, 0.3, 0.2, 4.0])
HOURS_GOOD = np.array([1, 0.6, 0.4, 0.3, 0.3, 0.4, 1, 2, 3, 4, 4.5, 5, 5.5, 5, 4.5, 4.5, 5, 5.5, 6.5, 8, 9, 8, 5,
                       2.5])
HOURS_FRAUD = np.array([4, 5, 6, 6, 5, 4, 3, 2.5, 2.5, 2.5, 3, 3, 3, 3, 3, 3, 3, 3, 3.5, 4, 4, 4, 4, 4])


def weekday(day):
    """0 = Monday ... 6 = Sunday; day 0 (2025-01-01) is a Wednesday."""
    return (np.asarray(day) + 2) % 7


def _season(day, h):
    doy = np.asarray(day) % 365
    lift = np.where((doy >= 334) & (doy <= 358), 1 + 0.6 * h, 1.0)
    return np.where(doy > 358, 1 - 0.2 * h, lift)


def _december(day):
    return (np.asarray(day) % 365) >= 334


def _active(knob, day):
    """Strength of a (start, s) or (start, days, s) knob on `day`, 0 when off."""
    if knob is None:
        return 0.0
    if len(knob) == 2:
        start, s = knob
        return float(s) if day >= start else 0.0
    start, days, s = knob
    return float(s) if start <= day < start + days else 0.0


@dataclass
class World:
    """A generated shop. `orders` has one row per order, sorted by time (see the module docstring for columns)."""
    orders: pd.DataFrame
    seed: int
    days: int
    knobs: dict = field(default_factory=dict)
    offset_hours: int = OFFSET_HOURS

    def labels_known_at(self, day: float) -> pd.Series:
        """1 where a chargeback has arrived by the end of day `day - 1`, else 0 (an order with no chargeback yet)."""
        o = self.orders
        return ((o.chargeback == 1) & (o.label_day < day)).astype(int)

    def describe(self) -> str:
        o = self.orders
        return (f"{len(o):,} orders over {self.days} days, {o.user_id.nunique():,} accounts, "
                f"fraud {o.is_fraud.mean():.2%}, chargebacks {o.chargeback.mean():.2%}")


def features(orders: pd.DataFrame, cols=FEATURES) -> pd.DataFrame:
    """The order columns a model may use at checkout, with device, category and region as pandas categoricals."""
    X = orders[list(cols)].copy()
    for c, cats in (("device", DEVICES), ("category", CATEGORIES), ("region", REGIONS)):
        if c in X:
            X[c] = pd.Categorical(X[c], categories=cats)
    return X


def _genuine(rng, day, n, users, knobs):
    w_cum, n_eligible = users["w_cum"], np.searchsorted(users["signup_sorted"], day + 1)
    k = max(int(n_eligible), 1)
    u_idx = np.searchsorted(w_cum[:k], rng.random(n) * w_cum[k - 1])
    u_idx = np.minimum(u_idx, k - 1)
    uid = users["order"][u_idx]
    s = _active(knobs.get("covariate"), day)
    p_dev = DEVICE_P + s * COV_SHIFT
    dev = rng.choice(3, n, p=p_dev / p_dev.sum())
    hour = rng.choice(24, n, p=HOURS_GOOD / HOURS_GOOD.sum())
    t = day + (hour + rng.random(n)) / 24
    second = users["card2_day"][uid]
    use2 = (second <= t) & (rng.random(n) < 0.4)
    card = np.where(use2, users["card2"][uid], users["card1"][uid])
    card_added = np.where(use2, second, users["signup"][uid])
    pc = CAT_GOOD_DEC if (_december(day) and knobs.get("holiday", 0)) else CAT_GOOD
    cat = rng.choice(5, n, p=pc)
    return dict(t=t, hour=hour, user_id=uid, card_id=card, device_id=uid * 4 + dev, dev=dev,
                region=users["region"][uid], postcode=users["postcode"][uid],
                account_age=t - users["signup"][uid], card_age=t - card_added,
                new_device=(rng.random(n) < 0.12).astype(int),
                mismatch=(rng.random(n) < (0.16 if _december(day) else 0.08)).astype(int), cat=cat,
                amount=np.exp(CAT_MU[cat] + DEV_MU[dev] + 0.6 * rng.standard_normal(n)),
                is_fraud=np.zeros(n, int), kind=np.zeros(n, int))


def _bursts(rng, day, n_bursts, users, knobs, ids, size_p=0.45, ring=False, testing=False):
    """Fraud bursts: one stolen card each, a few orders hours apart, on a new or a taken-over account."""
    if n_bursts == 0:
        return None
    frac = day / max(knobs["_days"] - 1, 1)
    s = min(1.0, knobs.get("drift", 0) * frac + _active(knobs.get("concept"), day))
    sc = _active(knobs.get("covariate"), day)
    p_dev = (DEVICE_P + sc * COV_SHIFT) * DEVICE_RISK
    dev = rng.choice(3, n_bursts, p=p_dev / p_dev.sum())
    reg = rng.choice(2, n_bursts, p=REGION_P * REGION_RISK / (REGION_P * REGION_RISK).sum())
    if ring:
        dev[:] = 2
    if testing:
        size = 6 + rng.poisson(6, n_bursts)
    else:
        size = rng.geometric(size_p, n_bursts)
    stealth = (rng.random(n_bursts) < 0.25 + 0.5 * s) & ~ring & ~testing   # looks like the account's owner
    new_acct = (rng.random(n_bursts) < 0.65 * (1 - 0.6 * s)) & ~stealth
    aged = rng.random(n_bursts) < s                   # new accounts registered weeks ago and left to age
    hours_p = (1 - s) * HOURS_FRAUD / HOURS_FRAUD.sum() + s * HOURS_GOOD / HOURS_GOOD.sum()
    h0 = rng.choice(24, n_bursts, p=hours_p) + rng.random(n_bursts)
    h0 = np.where(stealth, rng.choice(24, n_bursts, p=HOURS_GOOD / HOURS_GOOD.sum()) + rng.random(n_bursts), h0)
    k_eligible = max(int(np.searchsorted(users["signup_sorted"], day + 1)), 1)
    victim = users["order"][rng.integers(0, k_eligible, n_bursts)]
    new_card = (testing | ring | (rng.random(n_bursts) < 0.6) | new_acct) & ~stealth
    acct_birth = np.where(aged, day - rng.uniform(20, 90, n_bursts), day + h0 / 24 - rng.exponential(0.6, n_bursts))
    rows = []
    for b in range(n_bursts):
        k = int(size[b])
        gaps = np.concatenate([[0.0], rng.exponential(40 if not testing else 3, k - 1)]) / 1440
        t = day + h0[b] / 24 + np.cumsum(gaps)
        if new_acct[b]:
            uid, signup, postcode = ids["next_user"], acct_birth[b], int(rng.integers(10000, 50000) + 40000 * reg[b])
            ids["next_user"] += 1
            newdev = np.ones(k, int)
        else:
            uid, signup, postcode = int(victim[b]), users["signup"][victim[b]], users["postcode"][victim[b]]
            reg_b = users["region"][victim[b]]
            newdev = (rng.random(k) < (0.05 if stealth[b] else 0.85 * (1 - 0.7 * s))).astype(int)
        region = reg[b] if new_acct[b] else reg_b
        if ring:
            postcode = int(rng.choice([31402, 31407, 31415]))
            device_id = int(-1 - rng.integers(0, 5))
        else:
            device_id = -1000 - ids["next_dev"]
            ids["next_dev"] += 1
        if new_card[b]:
            card, card_added = ids["next_card"], t[0] - rng.exponential(0.3)
            ids["next_card"] += 1
        else:
            card, card_added = users["card1"][uid], users["signup"][uid]
        pc = CAT_FRAUD_DEC if (_december(day) and knobs.get("holiday", 0)) else CAT_FRAUD
        cat = np.full(k, 3) if testing else rng.choice(5, k, p=pc)
        premium = 0.15 if stealth[b] else 0.5 * (1 - s)
        amount = np.exp(CAT_MU[cat] + DEV_MU[dev[b]] + premium + 0.7 * rng.standard_normal(k))
        if testing:
            amount = rng.uniform(0.5, 2.0, k)
        p_mis = 0.95 if ring else (0.10 if stealth[b] else 0.55 * (1 - 0.8 * s))
        mismatch = (rng.random(k) < p_mis).astype(int)
        rows.append(dict(t=t, hour=np.floor((t % 1) * 24).astype(int), user_id=np.full(k, uid),
                         card_id=np.full(k, card), device_id=np.full(k, device_id), dev=np.full(k, dev[b]),
                         region=np.full(k, region), postcode=np.full(k, postcode),
                         account_age=np.maximum(t - signup, 0.0), card_age=np.maximum(t - card_added, 0.0),
                         new_device=newdev, mismatch=mismatch, cat=cat, amount=amount, is_fraud=np.ones(k, int),
                         kind=np.full(k, 3 if testing else (2 if ring else (1 if new_acct[b] else 4)))))
    return {key: np.concatenate([r[key] for r in rows]) for key in rows[0]}


def make_world(seed: int = 0, days: int = 365, users: int = 30_000, volume: float = 600.0,
               knobs: dict | None = None) -> World:
    """Generate `days` days of orders. `volume` is genuine orders on an ordinary Wednesday at the start."""
    k = dict(DEFAULT_KNOBS)
    k.update(knobs or {})
    rng = np.random.default_rng(seed)
    existing = rng.random(users) < 0.7
    signup = np.where(existing, -rng.uniform(1, 1500, users), rng.uniform(0, days, users))
    order = np.argsort(signup, kind="stable")
    w = rng.gamma(0.8, 1.0, users)
    region = (rng.random(users) < REGION_P[1]).astype(int)
    postcode = rng.integers(10000, 50000, users) + 40000 * region
    stray = rng.random(users) < 0.03                       # forwarding addresses: postcode of the other region
    postcode = np.where(stray, rng.integers(10000, 50000, users) + 40000 * (1 - region), postcode)
    card2_day = np.where(rng.random(users) < 0.5, signup + rng.exponential(120, users), np.inf)
    U = dict(signup=signup, order=order, signup_sorted=signup[order], w_cum=np.cumsum(w[order]), region=region,
             postcode=postcode, card1=np.arange(users) * 2, card2=np.arange(users) * 2 + 1, card2_day=card2_day)
    ids = {"next_user": users, "next_card": 2 * users, "next_dev": 0}
    kk = dict(k, _days=days)
    testing = (*k["card_testing"], 1.0) if k.get("card_testing") else None      # (start, days) -> on for days
    parts = []
    for day in range(days):
        mult = WEEKLY[weekday(day)] * _season(day, k.get("holiday", 0)) * (1 + 0.3 * day / 365)
        n = rng.poisson(volume * mult)
        parts.append(_genuine(rng, day, n, U, kk))
        p_dev = DEVICE_P + _active(k.get("covariate"), day) * COV_SHIFT
        risk = (p_dev / p_dev.sum()) @ DEVICE_RISK / (DEVICE_P @ DEVICE_RISK)   # so p(fraud | device) stays put
        rate = BASE_RATE * risk * (_active(k.get("label"), day) or 1.0)
        mean_size = 1 / 0.45
        nb = rng.poisson(n * rate / mean_size)
        for extra in (_bursts(rng, day, nb, U, kk, ids),
                      _bursts(rng, day, rng.poisson(n * BASE_RATE * _active(k.get("ring"), day) / 4), U, kk, ids,
                              size_p=0.25, ring=True),
                      _bursts(rng, day, rng.poisson(25 * _active(testing, day)), U, kk, ids,
                              testing=True)):
            if extra is not None:
                parts.append(extra)
    a = {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}
    keep = a["t"] < days                               # a burst that runs past the last day is cut there
    a = {key: v[keep] for key, v in a.items()}
    n = len(a["t"])
    coupon_p = 0.2 + 0.5 * np.array([_active(k.get("harmless"), d) for d in range(days)])
    day_of = np.floor(a["t"]).astype(int)
    coupon = (rng.random(n) < coupon_p[day_of]).astype(int)
    n_items = 1 + rng.poisson(CAT_ITEMS[a["cat"]])
    u = rng.random(n)
    chargeback = np.where(a["is_fraud"] == 1, u > 0.08, u < 0.002).astype(int)
    delay = np.where(a["is_fraud"] == 1, 2 + rng.gamma(2.0, 8.0, n), 10 + rng.gamma(2.0, 10.0, n))
    label_day = np.where(chargeback == 1, a["t"] + np.minimum(delay, 60.0), np.nan)
    ts = np.round((a["t"] * 24 - OFFSET_HOURS) * 3600).astype(np.int64)
    local_h = ts // 3600 + OFFSET_HOURS
    df = pd.DataFrame({
        "ts": ts, "day": local_h // 24, "hour_local": local_h % 24,
        "user_id": a["user_id"].astype(np.int64), "card_id": a["card_id"].astype(np.int64),
        "device_id": a["device_id"].astype(np.int64), "device": np.array(DEVICES)[a["dev"]],
        "region": np.array(REGIONS)[a["region"]], "postcode": a["postcode"].astype(int),
        "account_age_days": np.round(a["account_age"], 3), "card_age_days": np.round(a["card_age"], 3),
        "new_device": a["new_device"], "ship_bill_mismatch": a["mismatch"], "coupon": coupon,
        "category": np.array(CATEGORIES)[a["cat"]], "n_items": n_items, "amount": np.round(a["amount"], 2),
        "is_fraud": a["is_fraud"], "kind": a["kind"], "chargeback": chargeback, "label_day": label_day})
    df = df.sort_values("ts", kind="stable").reset_index(drop=True)
    first = (~df.duplicated("user_id")) & (df.user_id < users) & (signup[np.minimum(df.user_id, users - 1)] >= 0)
    df.loc[first, "new_device"] = 1
    df.insert(0, "order_id", np.arange(len(df), dtype=np.int64))
    return World(orders=df, seed=seed, days=days, knobs=k)


FAULTS = ("cents", "dropped_join", "null_feature", "renamed_category", "duplicates")


def inject(orders: pd.DataFrame, fault: str, start_day: int, column: str = "card_age_days",
           seed: int = 0) -> pd.DataFrame:
    """A copy of `orders` with an upstream data fault from `start_day` on:
    cents             amounts arrive in cents (times 100)
    dropped_join      a join on a renamed key loses region B's account data: its ages become the default -1
    null_feature      `column` is missing (NaN) on every row
    renamed_category  'electronics' arrives as 'electronic'
    duplicates        a retried export repeats 5 % of the rows"""
    out = orders.copy()
    m = out.day >= start_day
    if fault == "cents":
        out.loc[m, "amount"] = out.loc[m, "amount"] * 100
    elif fault == "dropped_join":
        mb = m & (out.region == "B")
        out.loc[mb, ["account_age_days", "card_age_days"]] = -1.0
    elif fault == "null_feature":
        out.loc[m, column] = np.nan
    elif fault == "renamed_category":
        out["category"] = out["category"].astype(object)
        out.loc[m & (out.category == "electronics"), "category"] = "electronic"
    elif fault == "duplicates":
        rng = np.random.default_rng(seed)
        idx = out.index[m][rng.random(int(m.sum())) < 0.05]
        out = pd.concat([out, out.loc[idx]]).sort_values("ts", kind="stable").reset_index(drop=True)
    else:
        raise ValueError(f"unknown fault {fault!r}; known: {', '.join(FAULTS)}")
    return out


def events(world: World, seed: int = 1) -> pd.DataFrame:
    """The event log the orders came from: one or more logins before each order, the order itself, and declined
    attempts before some fraud orders. Columns: ts, kind, user_id, card_id, device_id, order_id (-1 if none)."""
    rng = np.random.default_rng(seed)
    o = world.orders
    n = len(o)
    nlog = 1 + rng.poisson(np.where(o.is_fraud == 1, 0.3, 0.6))
    rep = np.repeat(np.arange(n), nlog)
    login_ts = o.ts.values[rep] - rng.integers(30, 1800, len(rep))
    ndec = rng.poisson(np.where(o.is_fraud == 1, 0.8, 0.02))
    rd = np.repeat(np.arange(n), ndec)
    dec_ts = o.ts.values[rd] - rng.integers(5, 300, len(rd))
    cols = ["user_id", "card_id", "device_id"]
    parts = [pd.DataFrame({"ts": login_ts, "kind": "login", **{c: o[c].values[rep] for c in cols},
                           "order_id": -1}),
             pd.DataFrame({"ts": dec_ts, "kind": "declined", **{c: o[c].values[rd] for c in cols}, "order_id": -1}),
             pd.DataFrame({"ts": o.ts.values, "kind": "order", **{c: o[c].values for c in cols},
                           "order_id": o.order_id.values})]
    ev = pd.concat(parts, ignore_index=True)
    return ev.sort_values(["ts", "kind"], kind="stable").reset_index(drop=True)


HOLIDAYS = (0, 358, 359)               # days of the year the stores are nearly closed


def demand_panel(seed: int = 0, stores: int = 20, items: int = 75, days: int = 730) -> pd.DataFrame:
    """Daily units sold per store and item: trend, weekly and yearly cycles, holidays, planned promotions (known in
    advance), items launched late (zeros before `launch_day`) and slow sellers with mostly-zero days.
    Columns: day, store, item, units, promo, holiday, launch_day."""
    rng = np.random.default_rng(seed)
    d = np.arange(days)
    size = rng.lognormal(0.0, 0.5, stores)
    pop = rng.lognormal(0.0, 1.1, items)
    pop[rng.random(items) < 0.2] *= 0.05                    # slow sellers
    trend = rng.normal(0.15, 0.2, items)
    week_amp = rng.uniform(0.05, 0.35, items)
    year_amp = rng.uniform(0.0, 0.4, items)
    year_phase = rng.uniform(0, 2 * np.pi, items)
    launch = np.where(rng.random(items) < 0.1, rng.integers(days // 2, days - 60, items), 0)
    doy = d % 365
    hol = np.isin(doy, HOLIDAYS)
    pre = (doy >= 350) & (doy <= 357)
    wk = np.array([1.0, 0.95, 0.95, 1.0, 1.15, 1.35, 1.1])[weekday(d)]
    promo = np.zeros((items, days), bool)
    for i in range(items):
        for s in rng.integers(0, days - 7, rng.poisson(days / 120)):
            promo[i, s:s + 7] = True
    rows = []
    for s in range(stores):
        for i in range(items):
            mu = (3.0 * size[s] * pop[i] * np.exp(trend[i] * d / 365) * (1 + week_amp[i] * (wk - 1) / 0.2)
                  * (1 + year_amp[i] * np.sin(2 * np.pi * d / 365 + year_phase[i])) * np.where(hol, 0.3, 1.0)
                  * np.where(pre, 1.4, 1.0) * np.where(promo[i], 1.6, 1.0))
            mu = np.where(d < launch[i], 0.0, np.maximum(mu, 0.0))
            r = 5.0
            units = rng.poisson(rng.gamma(r, mu / r + 1e-12))
            rows.append((np.full(days, s), np.full(days, i), units, promo[i]))
    st, it, un, pr = (np.concatenate(x) for x in zip(*rows, strict=True))
    return pd.DataFrame({"day": np.tile(d, stores * items), "store": st.astype(np.int16), "item": it.astype(np.int16),
                         "units": un.astype(np.int32), "promo": pr.astype(np.int8),
                         "holiday": np.tile(hol, stores * items).astype(np.int8),
                         "launch_day": launch[it].astype(np.int16)})


def promotion_panel(seed: int = 0, markets: int = 40, weeks: int = 52, start_week: int = 30, effect: float = 0.08,
                    selection: float = 1.0, accelerate: float = 0.0) -> pd.DataFrame:
    """Weekly orders of `markets` markets. Markets opt into a free-delivery promotion from `start_week`, and the
    more a market was growing the likelier it opted in (`selection`; 0 = a coin flip). The promotion raises log
    orders by `effect`. `accelerate` > 0 makes opted-in markets speed up in the 12 weeks before the start, so their
    trends are not parallel. df.attrs['true_effect'] holds `effect`.
    Columns: market, week, orders, treated, post, size, past_growth."""
    rng = np.random.default_rng(seed)
    a = rng.normal(np.log(2000), 0.5, markets)
    g = rng.normal(0.10, 0.08, markets)
    z = (g - 0.10) / 0.08
    treated = (rng.random(markets) < 1 / (1 + np.exp(-2.0 * selection * z))).astype(int)
    w = np.arange(weeks)
    rows = []
    for m in range(markets):
        ramp = accelerate * treated[m] * np.clip(w - (start_week - 12), 0, None) / 52
        logy = (a[m] + g[m] * w / 52 + ramp + 0.05 * np.sin(2 * np.pi * w / 52)
                + effect * treated[m] * (w >= start_week) + rng.normal(0, 0.03, weeks))
        rows.append(pd.DataFrame({"market": m, "week": w, "orders": np.round(np.exp(logy)).astype(int),
                                  "treated": treated[m], "post": (w >= start_week).astype(int),
                                  "size": round(float(np.exp(a[m])), 0),
                                  "past_growth": round(float(g[m] + rng.normal(0, 0.02)), 4)}))
    df = pd.concat(rows, ignore_index=True)
    df.attrs["true_effect"] = effect
    return df


def nudge_trial(seed: int = 0, n: int = 20_000, push: float = 1.2, effect: float = 4.0) -> pd.DataFrame:
    """A randomised nudge (Z) to use a new feature (D), and each user's spend (Y). Engaged users use the feature
    more and spend more anyway; engagement is not a column. The feature adds `effect` to spend, the nudge acts only
    through the feature, and `push` sets how much it raises use (small = a weak instrument).
    df.attrs['true_effect'] holds `effect`. Columns: Z, D, Y."""
    rng = np.random.default_rng(seed)
    u = rng.standard_normal(n)
    Z = (rng.random(n) < 0.5).astype(int)
    D = (rng.random(n) < 1 / (1 + np.exp(-(-1.5 + 1.0 * u + push * Z)))).astype(int)
    Y = np.round(30 + 8 * u + effect * D + rng.normal(0, 10, n), 2)
    df = pd.DataFrame({"Z": Z, "D": D, "Y": Y})
    df.attrs["true_effect"] = effect
    return df
