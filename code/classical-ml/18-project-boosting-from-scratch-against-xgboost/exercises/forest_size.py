"""Exercise 2: our forest with 10, 30 and 100 trees."""
import numpy as np
from s02_binner_fixed import Binner, table
from s04_forest import forest
from sklearn.metrics import roc_auc_score


def main(sizes=(10, 30, 100)):
    X, y = table()
    Xa, Xb, ya, yb = X[:4000], X[4000:], y[:4000], y[4000:]
    binner = Binner().fit(Xa)
    Ba, Bb = binner.transform(Xa), binner.transform(Xb)
    trees = forest(Ba, ya, trees=max(sizes))
    preds = np.array([t.predict(Bb) for t in trees])
    return {k: round(float(roc_auc_score(yb, preds[:k].mean(0))), 4) for k in sizes}


if __name__ == "__main__":
    print(main())
