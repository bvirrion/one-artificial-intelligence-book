import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = load_breast_cancer(return_X_y=True)
leaky, clean = [], []
for seed in range(20):
    folds = KFold(5, shuffle=True, random_state=seed)
    scaled_on_all = StandardScaler().fit_transform(X)
    leaky.append(cross_val_score(LogisticRegression(), scaled_on_all, y, cv=folds).mean())
    pipeline = make_pipeline(StandardScaler(), LogisticRegression())
    clean.append(cross_val_score(pipeline, X, y, cv=folds).mean())
print(f"scaler fitted on all rows  {np.mean(leaky):.4f}")
print(f"scaler fitted inside folds {np.mean(clean):.4f}")
print(f"gap in points {100 * (np.mean(leaky) - np.mean(clean)):.3f}")
