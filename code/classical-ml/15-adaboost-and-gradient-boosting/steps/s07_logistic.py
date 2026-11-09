import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor


def log_loss(y, F):
    """Mean log-loss of labels y in {0, 1} under log-odds F, computed stably."""
    return float(np.mean(np.logaddexp(0, F) - y * F))


def pseudo_residuals(y, F):
    """Minus the gradient of the log-loss with respect to each row's log-odds."""
    return y - 1 / (1 + np.exp(-F))


def boost_logistic(X, y, rounds, rate=0.1, depth=2, residuals=pseudo_residuals):
    F0 = np.log(y.mean() / (1 - y.mean()))
    F = np.full(len(y), F0)
    trees, losses = [], []
    for _ in range(rounds):
        tree = DecisionTreeRegressor(max_depth=depth, random_state=0).fit(X, residuals(y, F))
        F += rate * tree.predict(X)
        trees.append(tree)
        losses.append(log_loss(y, F))
    return F0, trees, losses


if __name__ == "__main__":
    X, y = load_breast_cancer(return_X_y=True)
    Xa, Xb, ya, yb = train_test_split(X, y, test_size=0.4, random_state=0, stratify=y)
    F = np.random.default_rng(0).normal(size=len(ya))
    step = 1e-6
    numeric = np.array([(log_loss(ya, F + step * np.eye(len(ya))[i]) - log_loss(ya, F - step * np.eye(len(ya))[i]))
                        / (2 * step) for i in range(5)])
    print("finite differences, first five rows:", (-len(ya) * numeric).round(6).tolist())
    print("pseudo-residuals,   first five rows:", pseudo_residuals(ya, F)[:5].round(6).tolist())
    F0, trees, losses = boost_logistic(Xa, ya, 200)
    Fb = F0 + 0.1 * sum(t.predict(Xb) for t in trees)
    print(f"training log-loss after 1, 50, 200 rounds: {losses[0]:.3f} {losses[49]:.3f} {losses[199]:.3f}")
    print(f"test log-loss {log_loss(yb, Fb):.3f}, test accuracy {np.mean((Fb > 0) == yb):.3f}")
