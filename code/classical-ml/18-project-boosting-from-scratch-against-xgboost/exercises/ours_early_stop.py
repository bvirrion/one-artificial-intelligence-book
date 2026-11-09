"""Exercise 4: early stopping in our booster, against XGBoost's, on the same validation rows."""
import numpy as np
import xgboost as xgb
from s02_binner_fixed import Binner, table
from s05_booster import boost, predict_margin, sigmoid


def log_loss(y, margin):
    p = sigmoid(margin)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def main(rounds=300, patience=20):
    X, y = table()
    Xt, Xv, yt, yv = X[:3000], X[3000:4000], y[:3000], y[3000:4000]
    binner = Binner().fit(Xt)
    trees, _ = boost(binner.transform(Xt), yt, rounds=rounds)
    Bv = binner.transform(Xv)
    curve = np.cumsum([0.3 * t.predict(Bv) for t in trees], axis=0)
    losses = [log_loss(yv, m) for m in curve]
    stop = len(losses)
    for i in range(len(losses)):  # stop once the best round is 'patience' rounds behind
        if i - int(np.argmin(losses[: i + 1])) >= patience:
            stop = i + 1
            break
    ours = int(np.argmin(losses[:stop]))
    params = {"objective": "binary:logistic", "eta": 0.3, "max_depth": 3, "lambda": 1.0, "base_score": 0.5,
              "nthread": 1, "eval_metric": "logloss"}
    booster = xgb.train(params, xgb.DMatrix(Xt, label=yt, nthread=1), rounds,
                        evals=[(xgb.DMatrix(Xv, label=yv, nthread=1), "v")], early_stopping_rounds=patience,
                        verbose_eval=False)
    assert np.allclose(curve[-1], predict_margin(trees, Bv))
    return ours, round(losses[ours], 4), booster.best_iteration, round(float(booster.best_score), 4)


if __name__ == "__main__":
    print(main())
