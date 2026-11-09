import numpy as np
import xgboost as xgb
from s01_grad_hess import grad_hess
from s04_one_tree import grow, predict_tree
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split


def boost(X, y, rounds, **tree_args):
    """Newton boosting from margin 0: each tree is grown on the gradient and Hessian at the current margin."""
    margin, trees = np.zeros(len(y)), []
    for _ in range(rounds):
        g, h = grad_hess(y, margin)
        trees.append(grow(X, g, h, **tree_args))
        margin += predict_tree(trees[-1], X)
    return trees


def margins(trees, X):
    return sum(predict_tree(tree, X) for tree in trees)


if __name__ == "__main__":
    X, y = load_breast_cancer(return_X_y=True)
    Xa, Xb, ya, yb = train_test_split(X, y, test_size=0.4, random_state=0, stratify=y)
    params = {"objective": "binary:logistic", "tree_method": "exact", "base_score": 0.5, "max_depth": 2,
              "eta": 0.3, "lambda": 1.0, "min_child_weight": 1.0, "nthread": 1}
    booster = xgb.train(params, xgb.DMatrix(Xa, label=ya, nthread=1), num_boost_round=50)
    trees = boost(Xa, ya, 50)
    print("rounds  largest margin difference: training rows   test rows   test accuracy, ours and library")
    for rounds in (1, 10, 50):
        diff = []
        for rows in (Xa, Xb):
            theirs = booster.predict(xgb.DMatrix(rows, nthread=1), output_margin=True, iteration_range=(0, rounds))
            diff.append(np.abs(margins(trees[:rounds], rows) - theirs).max())
        ours = margins(trees[:rounds], Xb) > 0
        theirs = booster.predict(xgb.DMatrix(Xb, nthread=1), iteration_range=(0, rounds)) > 0.5
        print(f"{rounds:6d} {diff[0]:30.1e} {diff[1]:11.1e} {np.mean(ours == yb):11.3f} {np.mean(theirs == yb):6.3f}")
    node = trees[6]["children"][0]
    print(f"round 7, ours:    1:[f{node['split']}<{node['cut']:.4f}] gain {node['gain']:.6f}")
    print("round 7, library:", booster.get_dump(with_stats=True)[6].splitlines()[1].strip())
