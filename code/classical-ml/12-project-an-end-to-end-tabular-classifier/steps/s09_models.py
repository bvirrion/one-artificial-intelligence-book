import time

from s01_table import campaign
from s04_pipeline import pipeline
from s06_sentinel import COLUMNS, with_flag
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC

FINAL = [c for c in COLUMNS if c not in ("rate", "confidence")]


def split(table):
    """The first 60 percent to fit, the next 20 to choose with, the last 20 for the one look at the end."""
    a, b = int(0.6 * len(table)), int(0.8 * len(table))
    return table.iloc[:a], table.iloc[a:b], table.iloc[b:]


def models():
    prepare = pipeline(FINAL)[0]
    return {"logistic": (pipeline(FINAL), 24000),
            "k-NN, k = 50": (make_pipeline(prepare, KNeighborsClassifier(50)), 4000),
            "SVM, defaults": (make_pipeline(prepare, SVC()), 4000),
            "SVM, adjusted": (make_pipeline(prepare, SVC(gamma=0.01, class_weight="balanced")), 4000)}


if __name__ == "__main__":
    fit, choose, _ = split(with_flag(campaign()))
    print("model           rows  fitted AUC  validation AUC  seconds (laptop)")
    for name, (model, rows) in models().items():
        part = fit.iloc[-rows:]
        start = time.perf_counter()
        model.fit(part[FINAL], part["y"])
        seconds = time.perf_counter() - start
        svm = name.startswith("SVM")

        def rank(rows, model=model, svm=svm):
            return model.decision_function(rows[FINAL]) if svm else model.predict_proba(rows[FINAL])[:, 1]

        own = roc_auc_score(part["y"], rank(part))
        print(f"{name:14s} {rows:6d} {own:12.3f} {roc_auc_score(choose['y'], rank(choose)):15.3f} {seconds:12.2f}")
