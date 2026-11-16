"""Exercise 4: three ways to encode 'no earlier order on this card', each used in training and in serving."""
import numpy as np
from skew import Shop, batch_features
from sklearn.metrics import roc_auc_score

shop = Shop()
X = batch_features(shop.o)
for name, fill in (("NaN (missing)", None), ("0 hours", 0.0), ("-1 (a sentinel)", -1.0), ("1 year", 8_760.0)):
    F = X if fill is None else X.fillna({"hours_since_card_prev": fill})
    model, t = shop.fit(F)
    p = model.predict_proba(F[shop.test])[:, 1]
    print(f"{name:16s}: AUC {roc_auc_score(shop.y[shop.test], p):.3f}, blocks {np.mean(p >= t):.2%}, "
          f"${shop.cost(p >= t, shop.test):,.0f} per 1,000")
