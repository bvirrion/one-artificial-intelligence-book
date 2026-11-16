"""Online gradient descent with one global learning rate against per-coordinate rates
(FTRL-Proximal with l1 = 0), each with its best alpha among six."""
import numpy as np
from adkit import upto
from sklearn.metrics import log_loss, roc_auc_score

S = upto("s04_ftrl", "batch = LogisticRegression(")
y = S.train.click.to_numpy()


def global_ogd(rows, y, alpha, beta=1.0, bits=18):
    """Online gradient descent, the rate alpha / (beta + sqrt(t)) shared by every
    coordinate."""
    w, loss = np.zeros(2**bits), np.empty(len(y))
    for t, (i, label) in enumerate(zip(rows, y, strict=True)):
        p = 1 / (1 + np.exp(-w[i].sum()))
        loss[t] = -np.log(p if label else 1 - p)
        w[i] -= alpha / (beta + np.sqrt(t + 1)) * (p - label)
    return w, loss


print("learning rate        alpha   progressive log loss   test log loss   1 - AUC")
for name, learn in (("global", lambda a: global_ogd(S.b_train, y, a)),
                    ("per coordinate", lambda a: S.ftrl(S.b_train, y, 0.0, alpha=a))):
    rows = []
    for alpha in (0.03, 0.1, 0.3, 1.0, 3.0, 10.0):
        w, loss = learn(alpha)
        p = 1 / (1 + np.exp(-w[S.b_test].sum(axis=1)))
        rows.append((1 - roc_auc_score(S.test.click, p), alpha, loss.mean(),
                     log_loss(S.test.click, p)))
    auc_loss, alpha, prog, test = min(rows)
    print(f"{name:18s} {alpha:7.2f} {prog:22.4f} {test:15.4f} {auc_loss:9.4f}")
