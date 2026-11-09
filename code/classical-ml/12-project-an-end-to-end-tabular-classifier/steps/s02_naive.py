import pandas as pd
from s01_table import campaign
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

table = campaign()
X = pd.get_dummies(table.drop(columns="y"))
X_train, X_test, y_train, y_test = train_test_split(X, table["y"], random_state=0)
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(X_train, y_train)
print(f"ten lines, AUC {roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]):.3f}")
print(f"accuracy {model.score(X_test, y_test):.3f}, saying no to all {1 - y_test.mean():.3f}")
