import xgboost as xgb
from sklearn.datasets import make_classification

# Generated: seven classes numbered 1 to 7, as many tables number their categories.
X, y = make_classification(n_samples=700, n_features=8, n_informative=5, n_classes=7, random_state=0)
y = y + 1
print("labels:", sorted(set(y.tolist())))
model = xgb.XGBClassifier(n_estimators=20, max_depth=3, n_jobs=1).fit(X, y)
