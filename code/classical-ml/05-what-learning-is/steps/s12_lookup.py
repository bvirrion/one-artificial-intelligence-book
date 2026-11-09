import numpy as np
from s06_validation import sample


class Lookup:
    """Memorises every pair. An unseen x gets the mean of all the labels."""

    def fit(self, x, y):
        self.table = dict(zip(x.tolist(), y.tolist(), strict=True))
        self.default = y.mean()
        return self

    def predict(self, x):
        return np.array([self.table.get(a, self.default) for a in x.tolist()])


def mse_of(model, x, y):
    return np.mean((model.predict(x) - y) ** 2)


rng = np.random.default_rng(6)
x, y = sample(30, rng)
x_new, y_new = sample(1000, rng)
for name, labels in (("real labels", y), ("shuffled labels", rng.permutation(y))):
    model = Lookup().fit(x, labels)
    print(f"{name:16s} training {mse_of(model, x, labels):.4f}  new points {mse_of(model, x_new, y_new):.4f}")
