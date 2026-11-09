import time

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostClassifier
from s10_greedy_ts import table
from sklearn.datasets import load_breast_cancer, make_classification
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split


def tables():
    """Three tables: generated numbers, generated numbers with a 1 500-value ID, and the bundled breast cancer."""
    X, y = make_classification(n_samples=10000, n_features=20, n_informative=8, flip_y=0.05, random_state=0)
    yield "numeric, 10k rows", pd.DataFrame(X), y, []
    Xa, Xb, ya, yb, ida, idb = table()
    ids = pd.Categorical(np.r_[ida, idb])
    yield "with an ID, 6k rows", pd.DataFrame(np.r_[Xa, Xb]).assign(id=ids), np.r_[ya, yb], ["id"]
    X, y = load_breast_cancer(return_X_y=True)
    yield "breast cancer", pd.DataFrame(X), y, []


def models(categorical):
    yield "XGBoost", xgb.XGBClassifier(n_jobs=1, enable_categorical=True), {}
    yield "LightGBM", lgb.LGBMClassifier(n_jobs=1, verbose=-1), {}
    yield "CatBoost", CatBoostClassifier(thread_count=1, verbose=0, allow_writing_files=False), (
        {"cat_features": categorical} if categorical else {})


if __name__ == "__main__":
    print("table                 library    test AUC on 2 splits    seconds per fit")
    for name, X, y, categorical in tables():
        for library, model, extra in models(categorical):
            aucs, seconds = [], []
            for split in range(2):
                Xa, Xb, ya, yb = train_test_split(X, y, test_size=0.3, random_state=split, stratify=y)
                if library == "CatBoost" and categorical:
                    Xa, Xb = Xa.astype({"id": str}), Xb.astype({"id": str})
                start = time.perf_counter()
                model.fit(Xa, ya, **extra)
                seconds.append(time.perf_counter() - start)
                aucs.append(roc_auc_score(yb, model.predict_proba(Xb)[:, 1]))
            print(f"{name:21s} {library:9s} {min(aucs):.4f} and {max(aucs):.4f} {np.mean(seconds):17.2f}")
