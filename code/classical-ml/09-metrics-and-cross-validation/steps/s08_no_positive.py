import warnings

import numpy as np
from s01_always_no import faults
from s07_kfold import kfold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

warnings.simplefilter("ignore")
X, y = faults(200, 0.015, seed=5)
print("faults", y.sum(), "of", len(y))
scores = []
for train, test in kfold(len(y), 5):
    model = LogisticRegression().fit(X[train], y[train])
    scores.append(roc_auc_score(y[test], model.predict_proba(X[test])[:, 1]))
    print(f"{int(y[test].sum())} faults in the test part, AUC {scores[-1]:.3f}")
print(f"mean {np.mean(scores):.3f}  mean of the folds that have one {np.nanmean(scores):.3f}")
