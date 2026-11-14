"""Rosenblatt's learning rule on AND: four examples, two weights and a bias, one pass over
the examples at a time until a pass makes no mistake."""
import numpy as np

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
AND = np.array([0, 0, 0, 1])


def predict(w, b, x):
    return int(w @ x + b > 0)


def train(X, y, passes=100):
    """On a mistake, add error times input to the weights, and the error to the bias."""
    w, b, mistakes = np.zeros(X.shape[1]), 0.0, []
    for _ in range(passes):
        wrong = 0
        for x, target in zip(X, y, strict=True):
            error = target - predict(w, b, x)
            if error:
                w, b, wrong = w + error * x, b + error, wrong + 1
        mistakes.append(wrong)
        if wrong == 0:
            break
    return w, b, mistakes


w, b, mistakes = train(X, AND)
print(f"AND: {len(mistakes)} passes, mistakes in each: {mistakes}")
print(f"weights {w}, bias {b}: outputs {[predict(w, b, x) for x in X]}")
