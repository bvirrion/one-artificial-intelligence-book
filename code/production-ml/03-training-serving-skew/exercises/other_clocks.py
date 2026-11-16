"""Exercise 5: the same service on servers set to other clocks; the batch features and the model are unchanged."""
import numpy as np
from skew import Shop, batch_features, serve, set_clock
from sklearn.metrics import roc_auc_score

shop = Shop()
X = batch_features(shop.o)
model, t = shop.fit(X)
for tz in ("Etc/GMT+5", "UTC", "Europe/Paris", "Asia/Tokyo"):
    set_clock(tz)
    S = serve(shop.o)
    F = X.assign(hour_local=S.hour_local)  # only the clock differs
    p = model.predict_proba(F[shop.test])[:, 1]
    print(f"{tz:12s}: hour shifted by {int((S.hour_local - X.hour_local).mode()[0]) % 24:2d}, "
          f"AUC {roc_auc_score(shop.y[shop.test], p):.3f}, blocks {np.mean(p >= t):.2%}, "
          f"${shop.cost(p >= t, shop.test):,.0f} per 1,000")
