import pandas as pd
from lab.shopworld import make_world

o = make_world(seed=0).orders
s = o.assign(when=pd.to_datetime(o.ts, unit="s"), one=1.0)
s = s.sort_values(["card_id", "ts"], kind="stable")  # each card's orders in time order
roll = s.set_index("when").groupby("card_id").one.rolling("24h")
counts = roll.sum()
# this order and the card's other orders in the 24 h up to it
o.loc[s.index, "card_orders_24h"] = counts.to_numpy()
print(o.groupby("is_fraud").card_orders_24h.describe()[["mean", "50%", "max"]])
print(f"orders with 2 or more in 24 h: {(o.card_orders_24h >= 2).mean():.2%}")
