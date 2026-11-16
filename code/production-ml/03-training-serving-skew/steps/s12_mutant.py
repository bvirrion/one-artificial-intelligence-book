import os
import time
from collections import Counter
from datetime import datetime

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


def online_v1(order: dict, last_seen: dict) -> dict:
    """The service as first deployed: the server's clock and a default of 0."""
    x = {c: order[c] for c in CHECKOUT}
    x["hour_local"] = datetime.fromtimestamp(order["ts"]).hour
    prev = last_seen.get(order["card_id"])
    x["hours_since_card_prev"] = (order["ts"] - prev) / 3600 if prev else 0.0
    return x


def adversarial(orders: pd.DataFrame) -> pd.DataFrame:
    """Rows chosen to break a feature: day edges, a card's first order, equal times."""
    midnight = 300 * 86_400 - OFFSET_HOURS * 3600  # the shop's midnight, day 300
    times = [midnight - 1, midnight, midnight + 68_399, midnight + 68_400,
             midnight + 86_399, midnight + 86_399]  # 19:00 local is midnight UTC
    rows = orders.iloc[:len(times)].copy().assign(ts=times, card_id=7)
    return rows.reset_index(drop=True)


def parity(batch_fn, online_fn, rows: pd.DataFrame) -> list:
    """The feature parity check: both paths on the same rows, every value compared."""
    batch, last_seen, out = batch_fn(rows), {}, []
    for order in rows.to_dict("records"):
        out.append(online_fn(order, last_seen))
        last_seen[order["card_id"]] = order["ts"]
    online = features(pd.DataFrame(out, index=rows.index), COLS)
    same = (batch == online) | (batch.isna() & online.isna())
    return [(c, i) for c in COLS for i in rows.index if not same.at[i, c]]


o = make_world(seed=0).orders
rows = pd.concat([adversarial(o), o.sample(1_000, random_state=0)], ignore_index=True)
for tz in ("UTC", "Etc/GMT+5", "Asia/Tokyo"):
    os.environ["TZ"] = tz
    time.tzset()
    failed = parity(batch_features, online_v1, rows)
    print(f"TZ={tz:10s}: {len(failed)} failures", dict(Counter(c for c, _ in failed)))
