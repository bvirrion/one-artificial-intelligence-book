"""Exercise 7: a property-based check of parity. Random valid orders, served against batch, for each service."""
import numpy as np
import pandas as pd
import service as S
from lab.shopservice import CATEGORICAL, ScoringService, batch_features

reg = S.registry()
booster, m = reg.load("order-risk", 1)
rng = np.random.default_rng(0)
N = 500
cards = S.o.card_id.to_numpy()
num = {c: rule for c, rule in S.schema.items() if isinstance(rule, tuple)}
rows = {"order_id": np.arange(N) + 10**7, "ts": rng.integers(270 * 86_400, 300 * 86_400, N),
        "card_id": rng.choice(cards, N), "user_id": 0, "device_id": 0}
for c, (low, high) in num.items():
    high = min(high, 3_000.0)  # an age has no upper bound in the schema
    values = rng.uniform(low, high, N)
    integer = c in ("n_items", "new_device", "ship_bill_mismatch", "coupon")
    rows[c] = np.round(values).astype(int) if integer else np.round(values, 2)
for c, values in CATEGORICAL.items():
    rows[c] = rng.choice(list(values), N)
frame = pd.DataFrame(rows)
orders = frame.to_dict("records")
want = booster.predict(batch_features(frame, S.store, S.VIEWS)[m["columns"]])
for fault in (None, "utc_hour", "leaky_window"):
    svc = ScoringService(reg, "order-risk", S.store, fault=fault)
    got = np.array([svc.score(order)["score"] for order in orders])
    print(f"{fault or 'clean':13s}: {int((got != want).sum()):3d} of {N} random orders differ")
same_ts = int(np.isin(frame.ts, S.o.ts[S.o.card_id.isin(frame.card_id)]).sum())
print(f"random orders whose timestamp matches an event of a sampled card: {same_ts}")
