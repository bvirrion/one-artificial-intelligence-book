"""Exercise 8: the skew report of s09 for a third skew: the service sends the amount in cents."""
import numpy as np
from lab.shopworld import inject
from skew import Shop, batch_features

shop = Shop()
X = batch_features(shop.o)
model, t = shop.fit(X)
cents = inject(shop.o, "cents", 0).amount  # every amount multiplied by 100
test = X[shop.test]
base = model.predict_proba(test)[:, 1]
for name, col, values in (("amount in cents", "amount", cents[shop.test]),
                          ("amount + 1 cent", "amount", test.amount + 0.01),
                          ("n_items + 1", "n_items", test.n_items + 1)):
    p = model.predict_proba(test.assign(**{col: values.to_numpy()}))[:, 1]
    print(f"{name:16s}: mismatch {np.mean(values.to_numpy() != test[col].to_numpy()):.2%}, decisions changed "
          f"{int(((p >= t) != (base >= t)).sum())}, blocks {np.mean(p >= t):.2%}, "
          f"${shop.cost(p >= t, shop.test):,.0f} per 1,000")
