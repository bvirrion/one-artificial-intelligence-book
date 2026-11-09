import numpy as np
from s08_impurity_importance import NAMES, fitted, table
from sklearn.inspection import permutation_importance


def permuted_drop(model, X, y, repeats=10, seed=0):
    """Accuracy lost when one column is shuffled on held-out rows, averaged over repeats."""
    rng = np.random.default_rng(seed)
    base = model.score(X, y)
    drops = np.zeros((X.shape[1], repeats))
    for j in range(X.shape[1]):
        for r in range(repeats):
            Xp = X.copy()
            Xp[:, j] = rng.permutation(Xp[:, j])
            drops[j, r] = base - model.score(Xp, y)
    return drops.mean(axis=1), drops.std(axis=1)


if __name__ == "__main__":
    (Xa, ya), (Xb, yb) = table(), table(seed=1)  # held-out rows from the same generator
    forest = fitted(Xa, ya)
    mean, std = permuted_drop(forest, Xb, yb)
    print(f"held-out accuracy {forest.score(Xb, yb):.3f}; permutation importance")
    for j in np.argsort(-mean):
        print(f"  {NAMES[j]:18s} {mean[j]:6.3f} +- {std[j]:.3f}")
    theirs = permutation_importance(forest, Xb, yb, n_repeats=10, random_state=0)
    print(f"largest gap to scikit-learn's means: {np.max(np.abs(mean - theirs.importances_mean)):.3f}")
