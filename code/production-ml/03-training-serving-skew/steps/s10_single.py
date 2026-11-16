import os
import time

import numpy as np
import pandas as pd
from lab.shopworld import FEATURES, OFFSET_HOURS, features, make_world

CHECKOUT = [c for c in FEATURES if c != "hour_local"]  # columns the request carries
COLS = CHECKOUT + ["hour_local", "hours_since_card_prev"]
os.environ["TZ"] = "UTC"  # the production containers run on UTC
time.tzset()


def hour_local(ts):
    """The shop's hour of day, for one timestamp or an array of them."""
    return (ts // 3600 + OFFSET_HOURS) % 24


def hours_since(prev_ts, ts):
    """Hours since the card's previous order; NaN when there is none, in both paths."""
    return (ts - prev_ts) / 3600


def batch_features(orders: pd.DataFrame) -> pd.DataFrame:
    """The training pipeline: one vectorised pass over a table of orders."""
    X = features(orders, CHECKOUT)
    X["hour_local"] = hour_local(orders.ts)
    prev = orders.groupby("card_id").ts.shift()  # NaN for a card's first order
    X["hours_since_card_prev"] = hours_since(prev, orders.ts)
    return X[COLS]


def online_features(order: dict, last_seen: dict) -> dict:
    """The checkout service: one order at a time, with the same two functions."""
    x = {c: order[c] for c in CHECKOUT}
    x["hour_local"] = hour_local(order["ts"])
    x["hours_since_card_prev"] = hours_since(last_seen.get(order["card_id"], np.nan),
                                             order["ts"])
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
same = (X == S) | (X.isna() & S.isna())  # NaN only matches NaN
print(f"orders where any feature differs: {(~same.all(axis=1)).sum()} of {len(o):,}")
print(f"first orders on a card, NaN in both: {S.hours_since_card_prev.isna().sum():,}")
