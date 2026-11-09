import numpy as np
import xgboost as xgb
from s06_margins import table

Xa, Xb, ya, yb = table()


def run(rounds=300, **knobs):
    params = {"objective": "binary:logistic", "max_depth": 6, "eta": 0.3, "lambda": 1.0, "gamma": 0.0,
              "min_child_weight": 1.0, "eval_metric": "logloss", "nthread": 1} | knobs
    seen = {}
    booster = xgb.train(params, xgb.DMatrix(Xa, label=ya, nthread=1), rounds,
                        evals=[(xgb.DMatrix(Xb, label=yb, nthread=1), "valid")], evals_result=seen, verbose_eval=False)
    curve = np.array(seen["valid"]["logloss"])
    leaves = sum(line.count("leaf=") for line in booster.get_dump())
    return curve, leaves


if __name__ == "__main__":
    print("setting                 leaves in 300 trees   best valid log-loss  at round   at round 300")
    for name, knobs in (("defaults", {}), ("lambda 0", {"lambda": 0.0}), ("lambda 10", {"lambda": 10.0}),
                        ("gamma 1", {"gamma": 1.0}), ("min_child_weight 10", {"min_child_weight": 10.0})):
        curve, leaves = run(**knobs)
        print(f"{name:22s} {leaves:20d} {curve.min():20.4f} {curve.argmin() + 1:9d} {curve[-1]:13.4f}")
