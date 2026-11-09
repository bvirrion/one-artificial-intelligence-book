import numpy as np
from s01_table import campaign
from s06_sentinel import COLUMNS, with_flag
from s07_in_time import scores
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold, TimeSeriesSplit


def tells_time(table, column):
    """Adversarial validation on one column: can it tell the later half of the file from the earlier half?"""
    half = len(table) // 2
    label = np.r_[np.zeros(half), np.ones(len(table) - half)]
    order = np.random.default_rng(0).permutation(len(table))
    cut = len(table) // 2
    rows = table[[column]].to_numpy(dtype=float)
    model = HistGradientBoostingClassifier(max_iter=30, random_state=0).fit(rows[order[:cut]], label[order[:cut]])
    return roc_auc_score(label[order[cut:]], model.predict_proba(rows[order[cut:]])[:, 1])


if __name__ == "__main__":
    table = with_flag(campaign())
    numeric = [c for c in COLUMNS if c != "job"]
    for column in numeric:
        print(f"{column:12s} tells time, AUC {tells_time(table, column):.3f}")
    without = [c for c in COLUMNS if c not in ("rate", "confidence")]
    folds = TimeSeriesSplit(5)
    a, b = scores(table, COLUMNS, folds), scores(table, without, folds)
    print("with the two time columns   ", np.round(a, 3), f"mean {a.mean():.3f}")
    print("without them                ", np.round(b, 3), f"mean {b.mean():.3f}")
    random = KFold(5, shuffle=True, random_state=0)
    print(f"random folds: with them {scores(table, COLUMNS, random).mean():.3f},"
          f" without them {scores(table, without, random).mean():.3f}")
