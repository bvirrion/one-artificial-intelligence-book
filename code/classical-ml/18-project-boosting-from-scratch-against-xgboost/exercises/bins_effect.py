"""Exercise 1: fewer bins in our booster, and the test AUC."""
from s02_binner_fixed import Binner, table
from s05_booster import boost, predict_margin
from sklearn.metrics import roc_auc_score


def main(bin_counts=(8, 16, 64, 256)):
    X, y = table()
    Xa, Xb, ya, yb = X[:4000], X[4000:], y[:4000], y[4000:]
    out = {}
    for nb in bin_counts:
        binner = Binner(nb).fit(Xa)
        trees, _ = boost(binner.transform(Xa), ya, nbins=nb)
        out[nb] = round(float(roc_auc_score(yb, predict_margin(trees, binner.transform(Xb)))), 4)
    return out


if __name__ == "__main__":
    print(main())
