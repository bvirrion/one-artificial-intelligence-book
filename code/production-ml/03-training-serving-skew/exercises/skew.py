"""Shared by this chapter's exercise scripts: the two feature paths of the chapter, the model and the costs."""
import os
import time
from datetime import datetime

import lightgbm as lgb
import numpy as np
import pandas as pd
from lab.shopworld import FEATURES, OFFSET_HOURS, features, make_world

CHECKOUT = [c for c in FEATURES if c != "hour_local"]
COLS = CHECKOUT + ["hour_local", "hours_since_card_prev"]
PARAMS = dict(n_estimators=300, learning_rate=0.05, num_leaves=31, n_jobs=1, deterministic=True,
              force_col_wise=True, verbose=-1, random_state=0)


def set_clock(tz: str) -> None:
    os.environ["TZ"] = tz
    time.tzset()


def batch_features(orders: pd.DataFrame) -> pd.DataFrame:
    X = features(orders, CHECKOUT)
    X["hour_local"] = (orders.ts // 3600 + OFFSET_HOURS) % 24
    X["hours_since_card_prev"] = orders.groupby("card_id").ts.diff() / 3600
    return X[COLS]


def online_v1(order: dict, last_seen: dict) -> dict:
    """The service as first deployed (s02): the server's clock and a default of 0."""
    x = {c: order[c] for c in CHECKOUT}
    x["hour_local"] = datetime.fromtimestamp(order["ts"]).hour
    prev = last_seen.get(order["card_id"])
    x["hours_since_card_prev"] = (order["ts"] - prev) / 3600 if prev else 0.0
    return x


def online_single(order: dict, last_seen: dict) -> dict:
    """The service with the shared definitions (s10)."""
    x = {c: order[c] for c in CHECKOUT}
    x["hour_local"] = (order["ts"] // 3600 + OFFSET_HOURS) % 24
    x["hours_since_card_prev"] = (order["ts"] - last_seen.get(order["card_id"], np.nan)) / 3600
    return x


def serve(orders: pd.DataFrame, online_fn=online_v1) -> pd.DataFrame:
    last_seen, rows = {}, []
    for order in orders.to_dict("records"):
        rows.append(online_fn(order, last_seen))
        last_seen[order["card_id"]] = order["ts"]
    return features(pd.DataFrame(rows, index=orders.index), COLS)


class Shop:
    """The world, its splits, the cost model of chapter 1 and a threshold chosen on the validation month."""

    def __init__(self):
        self.o = make_world(seed=0).orders
        self.y, self.amount = self.o.is_fraud.values, self.o.amount.values
        self.train = (self.o.day < 240).values
        self.val = self.o.day.between(240, 269).values
        self.test = (self.o.day >= 270).values

    def cost(self, block, m):
        y, a = self.y[m], self.amount[m]
        return 1000 * (25 * (block & (y == 0)).sum() + (a + 15)[~block & (y == 1)].sum()) / m.sum()

    def fit(self, X):
        model = lgb.LGBMClassifier(**PARAMS).fit(X[self.train], self.y[self.train])
        pv = model.predict_proba(X[self.val])[:, 1]
        grid = np.round(np.arange(0.02, 0.91, 0.02), 2)
        t = grid[int(np.argmin([self.cost(pv >= g, self.val) for g in grid]))]
        return model, t
