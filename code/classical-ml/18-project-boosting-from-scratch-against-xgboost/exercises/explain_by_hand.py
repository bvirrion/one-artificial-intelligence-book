"""Weekend problem: explain one prediction of a three-feature tree, by every coalition and every order."""
import itertools
import json

import numpy as np
import xgboost as xgb
from s02_binner_fixed import table
from s10_shapley import value


def main(row=7):
    X, y = table()
    X3 = X[:4000][:, [10, 1, 9]]  # alcohol, volatile acidity, sulphates
    params = {"objective": "binary:logistic", "max_depth": 2, "eta": 1.0, "base_score": 0.5, "nthread": 1}
    booster = xgb.train(params, xgb.DMatrix(X3, label=y[:4000], nthread=1), 1)
    tree = json.loads(booster.get_dump(dump_format="json", with_stats=True)[0])
    x = X3[row]
    v = {S: round(value(tree, x, set(S)), 4) for k in range(4) for S in itertools.combinations(range(3), k)}
    orders = {}
    for order in itertools.permutations(range(3)):
        gains, seen = [0.0] * 3, ()
        for j in order:
            after = tuple(sorted(seen + (j,)))
            gains[j] = round(v[after] - v[seen], 4)
            seen = after
        orders[order] = gains
    shapley = np.round(np.mean(list(orders.values()), axis=0), 4).tolist()
    library = booster.predict(xgb.DMatrix(X3[row:row + 1], nthread=1), pred_contribs=True)[0]
    return {"x": np.round(x, 3).tolist(), "tree": booster.get_dump(with_stats=True)[0], "v": v,
            "orders": orders, "shapley": shapley, "library": [round(float(v), 4) for v in library]}


if __name__ == "__main__":
    out = main()
    print(out["x"])
    print(out["tree"])
    for key in ("v", "orders"):
        for k, val in out[key].items():
            print(key, k, val)
    print("shapley", out["shapley"], "library", out["library"])
