"""Exercise 8: a correct window from as-of joins, by materialising a running count instead of a window."""
import numpy as np
import pandas as pd
from lab.featurestore import FeatureStore, FeatureView
from lab.shopworld import events, make_world

w = make_world(seed=0)
o = w.orders
ev = events(w)
orders = ev[ev.kind == "order"][["ts", "card_id"]].sort_values(["card_id", "ts"], kind="stable")
orders["running"] = orders.groupby("card_id").cumcount() + 1   # orders on the card so far, inclusive
table = orders.sort_values("ts", kind="stable")


def asof(at):
    q = pd.DataFrame({"ts": at, "card_id": o.card_id.to_numpy(), "row": np.arange(len(o))}).sort_values("ts")
    j = pd.merge_asof(q, table, on="ts", by="card_id", allow_exact_matches=False)
    return j.sort_values("row").running.fillna(0).to_numpy()


upper = asof(o.ts.to_numpy())                 # orders strictly before ts
lower = asof(o.ts.to_numpy() - 86_400)        # orders strictly before ts - 24 h
fs = FeatureStore(".lab-cache/production-ml/fs02-ex")
fs.register(FeatureView("card_orders_24h", "card_id", 86_400))
fs.ingest(ev)
exact = fs.get_historical(o, ["card_orders_24h"]).card_orders_24h.to_numpy()
print(f"two as-of joins on a running count agree with the store on {(upper - lower == exact).mean():.2%}")
