import numpy as np


def accuracy(weights, inputs, labels):
    """A model is a random hyperplane: it predicts 1 on the side its weights point to."""
    return np.mean((inputs @ weights > 0) == labels)


def run(rng, candidates=1000, n=100, fresh=10000):
    inputs, labels = rng.normal(size=(n, 5)), rng.integers(0, 2, n) == 1
    weights = rng.normal(size=(candidates, 5))
    scores = [accuracy(w, inputs, labels) for w in weights]
    best = weights[int(np.argmax(scores))]
    new_inputs, new_labels = rng.normal(size=(fresh, 5)), rng.integers(0, 2, fresh) == 1
    return max(scores), accuracy(best, new_inputs, new_labels)


rng = np.random.default_rng(5)
rows = np.array([run(rng) for _ in range(100)])
print("labels are coin flips; 1000 candidates, 100 test points, 100 repeats")
print(f"first repeat: best test score {rows[0, 0]:.3f}, the same model on fresh data {rows[0, 1]:.3f}")
print(f"mean:         best test score {rows[:, 0].mean():.3f}, the same model on fresh data {rows[:, 1].mean():.3f}")
