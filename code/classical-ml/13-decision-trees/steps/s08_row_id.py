import numpy as np
from s01_impurity import entropy
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split


def info_gain(column, y):
    """Entropy of the labels minus their entropy after one branch per value of the column."""
    after = sum(np.mean(column == v) * entropy(np.bincount(y[column == v])) for v in np.unique(column))
    return entropy(np.bincount(y)) - after


def split_info(column):
    return entropy(np.unique(column, return_counts=True)[1])


data = load_breast_cancer()
ids = np.random.default_rng(1).permutation(len(data.target))  # a customer number: unique, meaningless
Xa, Xb, ya, yb, ia, ib = train_test_split(data.data, data.target, ids, test_size=0.4, random_state=0,
                                          stratify=data.target)
edges = np.quantile(Xa, [0.25, 0.5, 0.75], axis=0)  # four bins per column, cut on the training rows only


def binned(X, i):
    return np.c_[np.stack([np.searchsorted(edges[:, j], X[:, j]) for j in range(X.shape[1])], axis=1), i]


A, B = binned(Xa, ia), binned(Xb, ib)
names = [*data.feature_names, "customer id"]
gain = np.array([info_gain(A[:, j], ya) for j in range(A.shape[1])])
ratio = gain / np.array([split_info(A[:, j]) for j in range(A.shape[1])])
print(f"label entropy {entropy(np.bincount(ya)):.3f} bits")
for title, score in (("information gain", gain), ("gain ratio", ratio)):
    print(f"top three by {title}:")
    for j in np.argsort(-score)[:3]:
        print(f"  {names[j]:20s} {score[j]:.3f}")
for j in (int(np.argmax(gain)), int(np.argmax(ratio))):  # one question, one branch per value seen in training
    vote = {v: np.bincount(ya[A[:, j] == v]).argmax() for v in np.unique(A[:, j])}
    train = np.mean([vote[v] for v in A[:, j]] == ya)
    guess = np.array([vote.get(v, np.bincount(ya).argmax()) for v in B[:, j]])  # unseen value: the majority
    print(f"one question on {names[j]}: train {train:.3f}, test {np.mean(guess == yb):.3f},"
          f" unseen values {np.mean([v not in vote for v in B[:, j]]):.3f}")
