import numpy as np
from s01_stump import predict_stump, stump


def adaboost(X, y, rounds, show=False):
    """Labels in {-1, +1}. Returns the rules, their votes alpha, and the weighted errors."""
    w = np.ones(len(y)) / len(y)
    rules, alphas, errors = [], [], []
    for r in range(rounds):
        rule = stump(X, y, w)
        eps = max(rule[0], 1e-12)
        alpha = 0.5 * np.log((1 - eps) / eps)
        h = predict_stump(rule, X)
        w = w * np.exp(-alpha * y * h)  # wrong rows grow by e^alpha, right rows shrink by e^-alpha
        w = w / w.sum()
        rules.append(rule)
        alphas.append(alpha)
        errors.append(eps)
        if show:
            print(f"round {r + 1}: x <= {rule[2]} gives {rule[3]:+d}, error {eps:.3f}, alpha {alpha:.3f},"
                  f" weights {w.round(3).tolist()}")
    return rules, np.array(alphas), np.array(errors)


def score(rules, alphas, X):
    return sum(a * predict_stump(rule, X) for rule, a in zip(rules, alphas, strict=True))


if __name__ == "__main__":
    X = np.array([[1.0], [2.0], [3.0], [4.0], [5.0]])
    y = np.array([1, 1, -1, -1, 1])
    rules, alphas, _ = adaboost(X, y, 3, show=True)
    print("vote:", np.sign(score(rules, alphas, X)).astype(int).tolist(), " labels:", y.tolist())
