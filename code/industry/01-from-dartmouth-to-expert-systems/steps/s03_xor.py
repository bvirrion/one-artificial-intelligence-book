"""The same rule on XOR, with a cap on the passes: without one the loop never ends, and with
one it stops on an answer that looks like progress."""
import numpy as np

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
AND = np.array([0, 0, 0, 1])
XOR = np.array([0, 1, 1, 0])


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


w, b, mistakes = train(X, XOR, passes=10_000)
right = sum(predict(w, b, x) == t for x, t in zip(X, XOR, strict=True))
print(f"XOR: {len(mistakes)} passes, mistakes in the last eight: {mistakes[-8:]}")
print(f"fewest mistakes in any pass: {min(mistakes)}; final weights right on {right} of 4")
print(f"weights {w}, bias {b}: outputs {[predict(w, b, x) for x in X]}")
