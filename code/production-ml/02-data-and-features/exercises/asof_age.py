"""Exercise 4: how old is the value an as-of join reads from the materialised window table?"""
import numpy as np
import pandas as pd
from lab.featurestore import FeatureStore, FeatureView
from lab.shopworld import events, make_world

w = make_world(seed=0)
o = w.orders
fs = FeatureStore(".lab-cache/production-ml/fs02-ex")
fs.register(FeatureView("card_orders_24h", "card_id", 86_400))
fs.ingest(events(w))
table = pd.read_csv(fs.materialise("card_orders_24h")).sort_values("ts")
asof = pd.merge_asof(o[["ts", "card_id"]], table.assign(prev_ts=table.ts),
                     on="ts", by="card_id", allow_exact_matches=False)
exact = fs.get_historical(o, ["card_orders_24h"]).card_orders_24h.to_numpy()
value = asof.card_orders_24h.fillna(0).to_numpy()
age_h = (o.ts.to_numpy() - asof.prev_ts.to_numpy()) / 3600
first = asof.prev_ts.isna().to_numpy()
differ = value != exact
print(f"orders with no earlier order on the card: {first.mean():.2%} (both read 0)")
print(f"orders where the two differ: {differ.mean():.2%}")
print(f"  hours since the card's previous order, median {np.median(age_h[differ]):.0f}, "
      f"share older than 24 h {(age_h[differ] > 24).mean():.2%}")
same = ~differ & ~first
print(f"orders with an earlier order where they agree: {same.mean():.2%}, "
      f"share of them within 24 h of it {(age_h[same] <= 24).mean():.2%}")
