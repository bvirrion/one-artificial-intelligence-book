import pandas as pd
from catboost import CatBoostClassifier
from s10_greedy_ts import table
from sklearn.metrics import roc_auc_score

Xa, Xb, ya, yb, ida, idb = table()
A = pd.DataFrame(Xa).assign(id=ida.astype(str))
B = pd.DataFrame(Xb).assign(id=idb.astype(str))
print("CatBoost, the raw ID as a categorical column   train AUC  test AUC")
for mode in ("Ordered", "Plain"):
    model = CatBoostClassifier(iterations=300, boosting_type=mode, thread_count=1, random_seed=0, verbose=0,
                               allow_writing_files=False)
    model.fit(A, ya, cat_features=["id"])
    train = roc_auc_score(ya, model.predict_proba(A)[:, 1])
    print(f"boosting_type {mode:8s} {train:33.3f} {roc_auc_score(yb, model.predict_proba(B)[:, 1]):9.3f}")
model = CatBoostClassifier(iterations=300, thread_count=1, random_seed=0, verbose=0, allow_writing_files=False)
model.fit(pd.DataFrame(Xa), ya)
print(f"no ID column {roc_auc_score(yb, model.predict_proba(pd.DataFrame(Xb))[:, 1]):46.3f}")
