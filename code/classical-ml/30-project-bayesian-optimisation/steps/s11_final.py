import numpy as np
import xgboost as xgb
from s01_objective import SEARCH, TEST, X, Y, settings
from s02_random import random_search
from s05_loop import bayes_opt
from s09_noise_floor import Surrogate
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

Xs, ys = X[SEARCH], Y[SEARCH]


def fresh_cv(params, splits=(1, 2, 3)):
    """CV AUC on the same search rows cut into folds the search never saw, averaged over three such cuts."""
    scores = []
    for split in splits:
        for a, b in StratifiedKFold(3, shuffle=True, random_state=split).split(Xs, ys):
            model = xgb.XGBClassifier(n_estimators=50, n_jobs=1, **params).fit(Xs[a], ys[a])
            scores.append(roc_auc_score(ys[b], model.predict_proba(Xs[b])[:, 1]))
    return float(np.mean(scores))


def test_auc(params):
    """Fit once on all the search rows; score once on the test rows, which no search has seen."""
    model = xgb.XGBClassifier(n_estimators=50, n_jobs=1, **params).fit(Xs, ys)
    return float(roc_auc_score(Y[TEST], model.predict_proba(X[TEST])[:, 1]))


if __name__ == "__main__":
    U, v = random_search(0)
    gap = np.mean([v[i] - fresh_cv(settings(U[i]), (1,)) for i in range(40)])
    print(f"all 40 random tries of seed 0: their CV minus one fresh cut, mean {gap:+.4f}")
    print("       random search              Bayesian optimisation")
    print("seed   CV best  fresh    test     CV best  fresh    test")
    rows = []
    for seed in range(10):
        row = []
        for U, v in (random_search(seed), bayes_opt(seed, surrogate=Surrogate)):
            best = settings(U[v.argmax()])
            row += [v.max(), fresh_cv(best), test_auc(best)]
        rows.append(row)
        print(f"{seed:4d}   " + "   ".join(f"{x:.4f}" for x in row))
    r = np.array(rows).mean(0)
    print("mean   " + "   ".join(f"{x:.4f}" for x in r))
    print(f"Bayesian minus random: CV best {r[3] - r[0]:+.4f}, fresh cuts {r[4] - r[1]:+.4f}, test {r[5] - r[2]:+.4f};"
          f" ahead on test in {np.sum(np.array(rows)[:, 5] > np.array(rows)[:, 2])} seeds of 10")
    defaults = {"learning_rate": 0.3, "max_depth": 6, "min_child_weight": 1.0, "reg_lambda": 1.0}
    print(f"library defaults: test {test_auc(defaults):.4f}")
