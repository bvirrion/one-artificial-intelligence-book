"""Exercise 5: a noise category with many levels, replaced by the mean label of its level."""
import common  # noqa: F401
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold


def means(level, y, levels):
    total, count = np.zeros(levels), np.zeros(levels)
    np.add.at(total, level, y)
    np.add.at(count, level, 1)
    return (total + 0.5) / (count + 1)


def main(rows=2000, levels=500, seed=0):
    rng = np.random.default_rng(seed)
    level, y = rng.integers(0, levels, rows), rng.integers(0, 2, rows)
    leaky, clean = [], []
    for train, test in KFold(5, shuffle=True, random_state=0).split(level):
        on_all, inside = means(level, y, levels), means(level[train], y[train], levels)
        for table, out in ((on_all, leaky), (inside, clean)):
            model = LogisticRegression().fit(table[level[train]][:, None], y[train])
            out.append(roc_auc_score(y[test], model.predict_proba(table[level[test]][:, None])[:, 1]))
    return float(np.mean(leaky)), float(np.mean(clean))


if __name__ == "__main__":
    print("encoded on all rows {:.3f}  encoded inside folds {:.3f}".format(*main()))
