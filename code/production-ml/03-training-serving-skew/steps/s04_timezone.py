import os
import time
from datetime import datetime

import pandas as pd
from lab.shopworld import FEATURES, OFFSET_HOURS, features, make_world

CHECKOUT = [c for c in FEATURES if c != "hour_local"]  # columns the request carries
COLS = CHECKOUT + ["hour_local", "hours_since_card_prev"]
os.environ["TZ"] = "UTC"  # the production containers run on UTC
time.tzset()


def batch_features(orders: pd.DataFrame) -> pd.DataFrame:
    """The training pipeline: one vectorised pass over a table of orders."""
    X = features(orders, CHECKOUT)
    X["hour_local"] = (orders.ts // 3600 + OFFSET_HOURS) % 24  # the shop's clock
    gap = orders.groupby("card_id").ts.diff() / 3600  # since the card's previous order
    X["hours_since_card_prev"] = gap  # NaN for a card's first order
    return X[COLS]


def online_features(order: dict, last_seen: dict) -> dict:
    """The checkout service: one order at a time, written by another team."""
    x = {c: order[c] for c in CHECKOUT}
    x["hour_local"] = datetime.fromtimestamp(order["ts"]).hour  # the server's clock
    prev = last_seen.get(order["card_id"])
    x["hours_since_card_prev"] = (order["ts"] - prev) / 3600 if prev else 0.0
    return x


def serve(orders: pd.DataFrame) -> pd.DataFrame:
    """Replay orders through the service; it remembers each card's last order."""
    last_seen, rows = {}, []
    for order in orders.to_dict("records"):
        rows.append(online_features(order, last_seen))
        last_seen[order["card_id"]] = order["ts"]
    return features(pd.DataFrame(rows, index=orders.index), COLS)


o = make_world(seed=0).orders
X = batch_features(o)
S = serve(o)
rows = o.sample(1_000, random_state=0).index
filled = X.loc[rows].fillna({"hours_since_card_prev": 0})  # no earlier order: 0 h
same = filled == S.loc[rows]
print(f"hour_local agrees on {same.hour_local.mean():.2%} of {len(rows):,} orders")
for h in (17, 18, 19, 22, 23, 0, 1):
    served = S.hour_local[X.hour_local == h].mode()[0]
    print(f"shop's hour {h:2d} is served as hour {served:2d}")
