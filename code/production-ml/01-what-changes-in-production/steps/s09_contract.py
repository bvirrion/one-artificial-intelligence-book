import lightgbm as lgb
import pandas as pd
from lab.shopworld import features, make_world

o = make_world(seed=0).orders
X, y = features(o), o.is_fraud.values
params = dict(n_estimators=300, learning_rate=0.05, num_leaves=31, n_jobs=1,
              deterministic=True, force_col_wise=True, verbose=-1, random_state=0)
early = (o.day < 240).values
model = lgb.LGBMClassifier(**params).fit(X[early], y[early])
payload = {  # what the checkout page sends for one order
    "amount": 129.90, "n_items": 2, "account_age_days": 412.6, "new_device": 0,
    "ship_bill_mismatch": 1, "hour_local": 23, "coupon": 0, "device": "desktop",
    "category": "electronics", "region": "B",
    "card_token": "tok_51ab", "postcode": 61804,
}
missing = sorted(set(X.columns) - set(payload))
extra = sorted(set(payload) - set(X.columns))
print("the model wants, checkout lacks:", missing)
print("checkout sends, the model ignores:", extra)
print(model.predict_proba(features(pd.DataFrame([payload])))[0, 1])
