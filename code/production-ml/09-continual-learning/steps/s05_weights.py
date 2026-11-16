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


def fit(o, X, day, r, window=WINDOW, mature=MATURE, half_life=None):
    """The model retrained on day r: orders of the `window` days that end `mature` days
    before r, with the chargebacks known on day r, each weighted by half for every
    `half_life` days of age if given; its threshold the cheapest on the last 30 of
    those days, by the same labels. Returns a function of rows: block."""
    rows = (day >= r - mature - window) & (day < r - mature)
    known = ((o.chargeback == 1) & (o.label_day < r)).to_numpy().astype(int)
    weight = 0.5 ** ((r - mature - day[rows]) / half_life) if half_life else None
    model = lgb.LGBMClassifier(**params).fit(X[rows], known[rows], sample_weight=weight)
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


def run(o, X, day, every, first=300, last=419, **kw):
    """Days first to last, the model retrained every `every` days (never if None)
    from day `first`: the blocks, and how many models were trained."""
    block, fits = np.zeros(len(o), bool), 0
    for r in range(first, last + 1, every or last + 1 - first):
        rows = (day >= r) & (day < min(r + (every or last + 1 - first), last + 1))
        block[rows] = fit(o, X, day, r, **kw)(rows)
        fits += 1
    return block, fits


print("retrained every 30 days on every matured day, days 300-539: cost per 1,000")
print("weights                        quiet shop  fraud moving")
for half_life in (90, 30):
    cells = []
    for o, X, day in (shop(migrate=0), shop()):
        rows = (day >= 300) & (day <= 539)
        block, _ = run(o, X, day, 30, last=539, window=10_000, half_life=half_life)
        cells.append(cost(o, block[rows], rows))
    label = f"half-life {half_life} days"
    print(f"{label:30s} {cells[0]:10.0f}  {cells[1]:12.0f}")
