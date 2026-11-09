import numpy as np
from s08_selected import noise, selected_first
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline


def selected_inside(X, y, keep=20):
    """The selection is one more step of the model: each fold repeats it on its own training rows."""
    pipeline = make_pipeline(SelectKBest(f_classif, k=keep), LogisticRegression())
    return cross_val_score(pipeline, X, y, cv=5, scoring="roc_auc").mean()


if __name__ == "__main__":
    first, inside = [], []
    for seed in range(10):
        X, y = noise(seed)
        first.append(selected_first(X, y))
        inside.append(selected_inside(X, y))
    print(f"selected on all rows    mean AUC {np.mean(first):.3f}  spread {np.std(first):.3f}")
    print(f"selected inside folds   mean AUC {np.mean(inside):.3f}  spread {np.std(inside):.3f}")
