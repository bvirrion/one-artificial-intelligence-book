import time

import numpy as np
from lab.featurestore import FeatureStore, FeatureView
from lab.shopworld import events, make_world

w = make_world(seed=0)
o = w.orders
VIEWS = [FeatureView("card_orders_24h", "card_id", 86_400),
         FeatureView("device_orders_24h", "device_id", 86_400),
         FeatureView("card_declined_1h", "card_id", 3_600, kind="declined"),
         FeatureView("user_logins_1h", "user_id", 3_600, kind="login")]
# refresh_s=0: every event is visible at once
fs = FeatureStore(".lab-cache/production-ml/fs02")
for view in VIEWS:
    fs.register(view)
fs.ingest(events(w))
names = [v.name for v in VIEWS]
replay = o[o.day >= 270].sample(2_000, random_state=0)  # checkout requests, replayed
offline = fs.get_historical(replay, names).to_numpy()
t0 = time.perf_counter()
online = np.array([[fs.get_online(row[v.entity], v.name, row.ts) for v in VIEWS]
                   for _, row in replay.iterrows()])
ms = (time.perf_counter() - t0) / len(replay) * 1e3
print(f"{len(replay)} replayed requests, {len(names)} features each")
print(f"online equals offline on {(online == offline).mean():.2%} of values")
print(f"{ms:.2f} ms per request for the four reads")
