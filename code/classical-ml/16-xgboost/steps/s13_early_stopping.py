import numpy as np
import xgboost as xgb
from s06_margins import table
from sklearn.metrics import log_loss

Xa, Xb, ya, yb = table()
Xv, yv, Xt, yt = Xb[:1000], yb[:1000], Xb[1000:], yb[1000:]  # validation rows choose the round; test rows only report
model = xgb.XGBClassifier(n_estimators=500, max_depth=6, learning_rate=0.3, early_stopping_rounds=20,
                          eval_metric="logloss", n_jobs=1)
model.fit(Xa, ya, eval_set=[(Xv, yv)], verbose=False)
print(f"best iteration {model.best_iteration}, trees kept in the model {model.get_booster().num_boosted_rounds()}")
default = model.predict_proba(Xt)[:, 1]
best = model.predict_proba(Xt, iteration_range=(0, model.best_iteration + 1))[:, 1]
everything = model.predict_proba(Xt, iteration_range=(0, model.get_booster().num_boosted_rounds()))[:, 1]
print(f"predict_proba equals the best iteration's: {np.array_equal(default, best)}")
print(f"test log-loss: best iteration {log_loss(yt, best):.4f}, all trees {log_loss(yt, everything):.4f}")
