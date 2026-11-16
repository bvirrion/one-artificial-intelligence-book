"""Weekend problem: how many logged requests a parity check must compare to see each skew, at a confidence c.

A skew that touches a share q of requests is missed by n independent requests with probability (1 - q)^n, so
n = ceil(ln(1 - c) / ln(1 - q)) requests are needed. The shares q are measured on the test months."""
import math

import numpy as np
from skew import Shop, batch_features, serve, set_clock

shop = Shop()
X = batch_features(shop.o)
model, t = shop.fit(X)
set_clock("UTC")
S = serve(shop.o)
test = shop.test
first = X.hours_since_card_prev.isna().values[test]
evening = ((X.hour_local >= 19) | (X.hour_local == 0)).values[test]
base = model.predict_proba(X[test])[:, 1] >= t
served = model.predict_proba(S[test])[:, 1] >= t
per_day = test.sum() / 95
shares = {
    "hour_local differs (UTC server)": float(np.mean(S.hour_local[test] != X.hour_local[test])),
    "hours_since_card_prev differs": float(first.mean()),
    "a decision differs (both skews)": float(np.mean(served != base)),
    "first order in the evening": float(np.mean(first & evening)),
    "one hour a year": 1 / (365 * 24),
}
print(f"test months: {test.sum():,} orders, {per_day:.1f} a day")
for name, q in shares.items():
    n99, n999 = (1 if q >= 1 else math.ceil(math.log(1 - c) / math.log(1 - q)) for c in (0.99, 0.999))
    print(f"{name:32s} q {q:.4%}  n(99%) {n99:>7,}  n(99.9%) {n999:>7,}  "
          f"days at 1% sampling {n99 / (0.01 * per_day):8.1f}")
