"""Exercise 7: a randomised parity test. Batches of random rows on a few cards, until each feature first fails."""
import numpy as np
import pandas as pd
from lab.shopworld import make_world
from skew import COLS, batch_features, features, online_v1, set_clock

orders = make_world(seed=0, days=30).orders


def random_rows(rng, n=50):
    rows = orders.sample(n, random_state=int(rng.integers(1 << 31))).copy()
    rows["ts"] = np.sort(rng.integers(0, 365 * 86_400, n))
    rows["card_id"] = rng.integers(0, 5, n)  # few cards, so some rows have a previous order
    return rows.reset_index(drop=True)


def failing(rows):
    batch, last_seen, out = batch_features(rows), {}, []
    for order in rows.to_dict("records"):
        out.append(online_v1(order, last_seen))
        last_seen[order["card_id"]] = order["ts"]
    online = features(pd.DataFrame(out), COLS)
    same = (batch == online) | (batch.isna() & online.isna())
    return [c for c in COLS if not same[c].all()]


for tz in ("Etc/GMT+5", "UTC"):
    set_clock(tz)
    rng, first = np.random.default_rng(0), {}
    for k in range(1, 201):
        for c in failing(random_rows(rng)):
            first.setdefault(c, k)
    print(f"TZ={tz}: first failing batch per feature {first or 'none in 200 batches'}")
