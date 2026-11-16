import time
import urllib.error

import numpy as np
from lab.featurestore import FeatureStore, FeatureView
from lab.shopservice import CATEGORICAL, CHECKOUT, batch_features, post
from lab.shopworld import events, make_world


def acceptance(url, orders, expected, budget_ms=50.0):
    """Every order answered, every score equal to the batch score bit for bit,
    and the 99th percentile of the latency within budget."""
    failures, ms = [], []
    for order, want in zip(orders, expected, strict=True):
        t0 = time.perf_counter()
        try:
            status, body = post(url + "/score", order, timeout=10.0)  # 200x the budget
        except urllib.error.URLError as err:
            raise SystemExit(f"ACCEPTANCE FAILED: no service at {url} "
                             f"({err.reason})") from err
        ms.append(1000 * (time.perf_counter() - t0))
        if status != 200:
            failures.append(f"order {order['order_id']}: "
                            f"status {status}, {body['error']}")
        elif body["score"] != want:
            failures.append(f"order {order['order_id']}: "
                            f"served {body['score']!r}, batch {want!r}")
    if np.percentile(ms, 99) > budget_ms:
        failures.append(f"p99 {np.percentile(ms, 99):.1f} ms "
                        f"over the {budget_ms:g} ms budget")
    return failures


w = make_world(seed=0)
o = w.orders
store = FeatureStore(".lab-cache/production-ml/fs06")  # read offline and online
store.register(FeatureView("card_orders_24h", "card_id", 86_400))
store.register(FeatureView("card_declined_1h", "card_id", 3_600, kind="declined"))
store.ingest(events(w))
VIEWS = ["card_orders_24h", "card_declined_1h"]
history = o[o.day < 210]  # everything the pipeline may learn from on day 270
schema = {c: tuple(float(v) for v in (history[c].min(), history[c].max()))
          for c in CHECKOUT if c not in CATEGORICAL}
schema.update({c: list(values) for c, values in CATEGORICAL.items()})
for c in ("account_age_days", "card_age_days"):  # an age is never negative (ch. 4)
    schema[c] = (0.0, float("inf"))
bad = np.zeros(len(o), bool)
for c, rule in schema.items():
    ok = o[c].between(*rule) if isinstance(rule, tuple) else o[c].isin(rule)
    bad |= ~ok.to_numpy()
X = batch_features(o, store, VIEWS)
before = bad[(o.day < 210).to_numpy()].sum()
print(f"rows breaking the schema before day 210: {before}; "
      f"on day 270: {bad[(o.day == 270).to_numpy()].sum()}")
print(X[o.day == 270].head(3).T.to_string())
