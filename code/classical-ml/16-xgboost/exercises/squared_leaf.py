"""Exercise 1: for squared loss, g = F - y and h = 1, so a leaf's weight is a shrunk mean residual."""
import xgboost as xgb
from sklearn.datasets import load_diabetes


def main():
    X, y = load_diabetes(return_X_y=True)
    out = {}
    for lam in (0.0, 1.0, 100.0):
        params = {"objective": "reg:squarederror", "base_score": 100.0, "eta": 1.0, "lambda": lam,
                  "gamma": 1e12, "nthread": 1}  # a huge gamma prunes every split: one leaf
        booster = xgb.train(params, xgb.DMatrix(X, label=y, nthread=1), 1)
        library = float(booster.get_dump()[0].split("leaf=")[1].split(",")[0])
        by_hand = (y - 100.0).sum() / (len(y) + lam)
        out[lam] = (library, float(by_hand))
    return out, len(y), float(y.mean())


if __name__ == "__main__":
    print(main())
