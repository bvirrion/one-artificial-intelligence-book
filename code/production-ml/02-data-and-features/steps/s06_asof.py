import pandas as pd
from lab.featurestore import FeatureStore, FeatureView
from lab.shopworld import events, make_world

w = make_world(seed=0)
o = w.orders
fs = FeatureStore(".lab-cache/production-ml/fs02")
fs.register(FeatureView("card_orders_24h", "card_id", 86_400))
fs.ingest(events(w))
# the offline table: (card, ts, value just after each order)
table = pd.read_csv(fs.materialise("card_orders_24h"))
print(table.head(3).to_string(index=False))

# the last value of the card strictly before each order
asof = pd.merge_asof(o[["order_id", "ts", "card_id"]], table.sort_values("ts"), on="ts",
                     by="card_id", allow_exact_matches=False)
exact = fs.get_historical(o, ["card_orders_24h"]).card_orders_24h
last = asof.card_orders_24h.fillna(0).to_numpy()
exact = exact.to_numpy()
print(f"as-of join and point-in-time window agree on {(last == exact).mean():.2%}")
print(f"the as-of value is the higher one on {(last > exact).mean():.2%} of orders")
