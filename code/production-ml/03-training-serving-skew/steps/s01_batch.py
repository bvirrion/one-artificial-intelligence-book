import pandas as pd
from lab.shopworld import FEATURES, OFFSET_HOURS, features, make_world

CHECKOUT = [c for c in FEATURES if c != "hour_local"]  # columns the request carries
COLS = CHECKOUT + ["hour_local", "hours_since_card_prev"]


def batch_features(orders: pd.DataFrame) -> pd.DataFrame:
    """The training pipeline: one vectorised pass over a table of orders."""
    X = features(orders, CHECKOUT)
    X["hour_local"] = (orders.ts // 3600 + OFFSET_HOURS) % 24  # the shop's clock
    gap = orders.groupby("card_id").ts.diff() / 3600  # since the card's previous order
    X["hours_since_card_prev"] = gap  # NaN for a card's first order
    return X[COLS]


o = make_world(seed=0).orders
X = batch_features(o)
print(X[COLS[-2:]].describe().loc[["count", "mean", "min", "max"]].round(2).to_string())
print(f"first order on the card (NaN): {X.hours_since_card_prev.isna().mean():.2%}")
