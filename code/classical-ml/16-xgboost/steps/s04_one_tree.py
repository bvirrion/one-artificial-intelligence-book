import numpy as np
from s03_gain import score


def best_split(X, g, h, lam, min_child_weight):
    """Exact greedy search: every column, every cut between two distinct sorted values."""
    G, H = g.sum(), h.sum()
    best = (0.0, None, None)
    for j in range(X.shape[1]):
        order = np.argsort(X[:, j], kind="stable")
        xs, GL, HL = X[order, j], np.cumsum(g[order]), np.cumsum(h[order])
        ok = (xs[:-1] < xs[1:]) & (HL[:-1] >= min_child_weight) & (H - HL[:-1] >= min_child_weight)
        gains = score(GL[:-1], HL[:-1], lam) + score(G - GL[:-1], H - HL[:-1], lam) - score(G, H, lam)
        gains = np.where(ok, gains, -np.inf)
        k = int(np.argmax(gains))
        if gains[k] > best[0]:
            best = (float(gains[k]), j, float((xs[k] + xs[k + 1]) / 2))
    return best


def grow(X, g, h, depth=0, max_depth=2, lam=1.0, min_child_weight=1.0, eta=0.3):
    split = best_split(X, g, h, lam, min_child_weight) if depth < max_depth else (0.0, None, None)
    if split[1] is None:
        return {"leaf": eta * -g.sum() / (h.sum() + lam), "cover": float(h.sum())}
    gain, j, t = split
    left = X[:, j] < t
    kids = [grow(X[rows], g[rows], h[rows], depth + 1, max_depth, lam, min_child_weight, eta) for rows in (left, ~left)]
    return {"split": j, "cut": t, "gain": gain, "cover": float(h.sum()), "children": kids}


def predict_tree(node, X):
    if "leaf" in node:
        return np.full(len(X), node["leaf"])
    left = X[:, node["split"]] < node["cut"]
    out = np.empty(len(X))
    out[left] = predict_tree(node["children"][0], X[left])
    out[~left] = predict_tree(node["children"][1], X[~left])
    return out


def show(node, indent=""):
    if "leaf" in node:
        print(f"{indent}leaf {node['leaf']:.6f}  (cover {node['cover']:.2f})")
        return
    print(f"{indent}f{node['split']} < {node['cut']:.6g}  gain {node['gain']:.4f}  cover {node['cover']:.2f}")
    for kid in node["children"]:
        show(kid, indent + "    ")


if __name__ == "__main__":
    import json

    import xgboost as xgb
    from s01_grad_hess import grad_hess
    from sklearn.datasets import load_breast_cancer
    from sklearn.model_selection import train_test_split

    X, y = load_breast_cancer(return_X_y=True)
    Xa, Xb, ya, yb = train_test_split(X, y, test_size=0.4, random_state=0, stratify=y)
    g, h = grad_hess(ya, np.zeros(len(ya)))  # base score 0.5 is margin 0
    print("ours:")
    show(grow(Xa, g, h))
    params = {"objective": "binary:logistic", "tree_method": "exact", "base_score": 0.5, "max_depth": 2,
              "eta": 0.3, "lambda": 1.0, "min_child_weight": 1.0, "nthread": 1}
    booster = xgb.train(params, xgb.DMatrix(Xa, label=ya), num_boost_round=1)
    print("xgboost's dump:")
    print(booster.get_dump(with_stats=True)[0].rstrip())
    print("root, as JSON:", json.loads(booster.get_dump(dump_format="json")[0])["split_condition"])
