import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score


def noise(seed=0, rows=100, columns=5000):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(rows, columns)), rng.integers(0, 2, rows)


def selected_first(X, y, keep=20):
    """Keep the columns that look best on every row, then cross-validate on what is left."""
    chosen = SelectKBest(f_classif, k=keep).fit_transform(X, y)
    return cross_val_score(LogisticRegression(), chosen, y, cv=5, scoring="roc_auc").mean()


if __name__ == "__main__":
    X, y = noise()
    print(f"5000 noise columns, best 20 kept on all rows: AUC {selected_first(X, y):.3f}")
