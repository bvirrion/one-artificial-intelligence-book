import lightgbm as lgb
import numpy as np
from lab.shopworld import features, make_world

params = dict(n_estimators=40, num_leaves=15, max_bin=63, learning_rate=0.1, n_jobs=1,
              deterministic=True, force_col_wise=True, verbose=-1, random_state=0)
MATURE, WINDOW = 30, 90  # labels are used 30 days after the order; 90 days of them
GRID = np.round(np.arange(0.04, 0.61, 0.02), 2)


def shop(migrate=2.0, drift=0.0, seed=0):
    """Two years of the shop. From day 180 fraud moves to the app: each day a further
    `migrate`/365 of the frauds on phones and desktops come from the app instead."""
    o = make_world(seed=seed, days=730, knobs={"drift": drift}).orders.copy()
    day, rng = o.day.to_numpy(), np.random.default_rng(seed)
    share = np.clip(migrate * (day - 180) / 365, 0, 1)
    move = (o.is_fraud == 1).to_numpy() & (o.device != "app").to_numpy()
    o.loc[move & (rng.random(len(o)) < share), "device"] = "app"
    return o, features(o), day


def fit(o, X, day, r, window=WINDOW, mature=MATURE):
    """The model retrained on day r: orders of the `window` days that end `mature` days
    before r, with the chargebacks known on day r; its threshold the cheapest on the
    last 30 of those days, by the same labels. Returns a function of rows: block."""
    rows = (day >= r - mature - window) & (day < r - mature)
    known = ((o.chargeback == 1) & (o.label_day < r)).to_numpy().astype(int)
    model = lgb.LGBMClassifier(**params).fit(X[rows], known[rows])
    last = (day >= r - mature - 30) & (day < r - mature)
    p = model.predict_proba(X[last])[:, 1]
    t = min(GRID, key=lambda t: cost(o, p >= t, last, known[last]))
    return lambda rows: model.predict_proba(X[rows])[:, 1] >= t


def cost(o, block, rows, labels=None):
    """Chapter 1's cost per 1,000 orders: $25 a good order blocked, amount + $15 a
    fraud passed. `block` is for the rows; the labels are the truth unless given."""
    y = o.is_fraud.to_numpy()[rows] if labels is None else labels
    amount = o.amount.to_numpy()[rows]
    return (25 * (block & (y == 0)).sum()
            + ((amount + 15) * (~block & (y == 1))).sum()) * 1000 / rows.sum()


worlds = {"quiet": shop(migrate=0), "moving": shop(), "drift": shop(0, drift=1.0)}
stale = {k: fit(*w, 180) for k, w in worlds.items()}
print("cost per 1,000 orders of the model of day 180, kept or retrained on each block")
print("days      quiet shop        fraud moving       the generator's drift")
print("          kept  retrained   kept  retrained   kept  retrained")
for lo in range(180, 720, 60):
    cells = []
    for k, (o, X, day) in worlds.items():
        rows = (day >= lo) & (day < lo + 60)
        fresh = fit(o, X, day, lo)
        cells += [cost(o, stale[k](rows), rows), cost(o, fresh(rows), rows)]
    pairs = zip(cells[::2], cells[1::2], strict=True)
    print(f"{lo}-{lo + 59}  " + "  ".join(f"{c:4.0f}  {f:9.0f} " for c, f in pairs))
