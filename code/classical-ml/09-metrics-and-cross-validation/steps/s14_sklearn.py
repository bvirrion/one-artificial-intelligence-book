import numpy as np
from s02_confusion import scored
from s05_roc import auc_pairs, auc_trapezoid
from s06_prevalence import average_precision
from s07_kfold import kfold
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

y, score = scored()
library = roc_auc_score(y, score)
print(f"AUC: gap by trapezoids {abs(auc_trapezoid(y, score) - library):.1e}")
print(f"AUC: gap by pairs {abs(auc_pairs(y, score) - library):.1e}")
print(f"average precision: gap {abs(average_precision(y, score) - average_precision_score(y, score)):.1e}")
X, t = load_breast_cancer(return_X_y=True)
folds = list(kfold(len(t), 5))
model = make_pipeline(StandardScaler(), LogisticRegression())
ours = [model.fit(X[a], t[a]).score(X[b], t[b]) for a, b in folds]
theirs = cross_val_score(model, X, t, cv=folds)
print(f"folds: largest gap {np.abs(np.array(ours) - theirs).max():.1e}")
