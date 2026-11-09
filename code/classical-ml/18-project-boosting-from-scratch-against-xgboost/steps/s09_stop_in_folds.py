import numpy as np
import xgboost as xgb
from s02_binner_fixed import table
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

BEST = {"max_depth": 2, "learning_rate": 0.138, "reg_lambda": 8.74, "subsample": 0.808}  # from the random search


def stopped(Xa, ya, seed):
    """Early stopping on a validation part carved from the training rows only."""
    Xt, Xv, yt, yv = train_test_split(Xa, ya, test_size=0.2, random_state=seed, stratify=ya)
    model = xgb.XGBClassifier(n_estimators=2000, early_stopping_rounds=30, n_jobs=1, random_state=seed, **BEST)
    return model.fit(Xt, yt, eval_set=[(Xv, yv)], verbose=False)


if __name__ == "__main__":
    X, y = table()
    Xa, ya, Xb, yb = X[:4000], y[:4000], X[4000:], y[4000:]  # Xb, yb: untouched until the last line
    rounds, scores = [], []
    for k, (a, b) in enumerate(StratifiedKFold(3, shuffle=True, random_state=0).split(Xa, ya)):
        model = stopped(Xa[a], ya[a], k)
        rounds.append(model.best_iteration + 1)
        scores.append(roc_auc_score(ya[b], model.predict_proba(Xa[b])[:, 1]))
    print(f"rounds chosen in each fold: {rounds}; CV AUC {np.mean(scores):.4f}")
    final = xgb.XGBClassifier(n_estimators=int(np.mean(rounds)), n_jobs=1, random_state=0, **BEST).fit(Xa, ya)
    print(f"retrained on all 4000 rows with {int(np.mean(rounds))} rounds;"
          f" untouched test AUC {roc_auc_score(yb, final.predict_proba(Xb)[:, 1]):.4f}")
