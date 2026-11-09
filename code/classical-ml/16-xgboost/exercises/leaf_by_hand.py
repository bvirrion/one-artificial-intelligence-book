"""Weekend problem: a leaf by hand. Two rounds on the chapter's eight rows, ours against the library's dump."""
import numpy as np
import xgboost as xgb
from s01_grad_hess import grad_hess
from s02_leaf_weight import x, y
from s04_one_tree import grow, predict_tree

SETTINGS = {"max_depth": 2, "lam": 1.0, "eta": 0.3}


def ours(min_child_weight, rounds=2):
    X = x[:, None]
    margin, trees, stats = np.zeros(len(y)), [], []
    for _ in range(rounds):
        g, h = grad_hess(y, margin)
        stats.append((g.round(4).tolist(), h.round(4).tolist()))
        trees.append(grow(X, g, h, min_child_weight=min_child_weight, **SETTINGS))
        margin = margin + predict_tree(trees[-1], X)
    return trees, stats, margin


def library(min_child_weight, rounds=2):
    params = {"objective": "binary:logistic", "tree_method": "exact", "base_score": 0.5, "max_depth": 2,
              "eta": 0.3, "lambda": 1.0, "min_child_weight": min_child_weight, "nthread": 1}
    data = xgb.DMatrix(x[:, None], label=y, nthread=1)
    booster = xgb.train(params, data, rounds)
    return booster.get_dump(with_stats=True), booster.predict(data, output_margin=True)


def leaves(node):
    return [round(node["leaf"], 4)] if "leaf" in node else [v for kid in node["children"] for v in leaves(kid)]


def main():
    out = {}
    for mcw in (0.0, 1.0):
        trees, stats, margin = ours(mcw)
        dumps, theirs = library(mcw)
        out[mcw] = {"leaves": [leaves(t) for t in trees], "stats": stats, "margin": margin.round(4).tolist(),
                    "library margin": np.round(theirs, 4).tolist(), "dumps": dumps,
                    "training log-loss": round(float(np.mean(np.logaddexp(0, margin) - y * margin)), 4),
                    "cuts": [[t["cut"]] + [k["cut"] for k in t["children"] if "cut" in k] for t in trees if "cut" in t]}
    return out


if __name__ == "__main__":
    for mcw, result in main().items():
        print("min_child_weight", mcw)
        for key, value in result.items():
            print(" ", key, value)
