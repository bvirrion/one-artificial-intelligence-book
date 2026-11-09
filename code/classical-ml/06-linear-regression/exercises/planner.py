"""The weekend problem: 90 percent intervals inside the range of the data and past it."""
import common  # noqa: F401
import numpy as np
from s01_rentals import make_rentals
from s03_scores import fit
from s06_more import design

Z = 1.645


def run(limit=0.65, seed=0, leverage=False, columns=None, hinge=False):
    table = make_rentals(seed)
    X, y, temp = design(table), table["count"], table["temp"]
    if columns is not None:
        X = X[:, columns]
    if hinge:
        X = np.column_stack([X, np.maximum(temp - 0.55, 0) ** 2])
    order = np.random.default_rng(seed).permutation(len(y))
    inside = temp[order] <= limit
    usable = order[inside]
    cut = int(len(usable) * 0.75)
    train, near = usable[:cut], usable[cut:]
    far = order[~inside]
    w = fit(X[train], y[train])
    sigma = np.sqrt(np.sum((y[train] - X[train] @ w) ** 2) / (len(train) - X.shape[1]))
    inverse = np.linalg.inv(X[train].T @ X[train])

    def covered(part):
        scale = np.full(len(part), sigma)
        if leverage:
            scale = sigma * np.sqrt(1 + np.sum((X[part] @ inverse) * X[part], axis=1))
        return np.abs(y[part] - X[part] @ w) <= Z * scale

    bias = float(np.mean(y[far] - X[far] @ w))
    return float(covered(near).mean()), float(covered(far).mean()), bias, len(far), float(sigma)


def averaged(repeats=30, **kwargs):
    rows = np.array([run(seed=s, **kwargs)[:3] for s in range(repeats)])
    return rows.mean(axis=0)


def limits():
    return [(limit, *averaged(limit=limit)) for limit in (0.55, 0.6, 0.65, 0.7, 0.75)]


if __name__ == "__main__":
    near, far, bias = averaged()
    print(f"limit 0.65: covered inside {near:.3f}, past the limit {far:.3f}, mean error past it {bias:+.0f}")
    near, far, bias = averaged(leverage=True)
    print(f"with leverage: inside {near:.3f}, past the limit {far:.3f}")
    near, far, bias = averaged(columns=[0, 1, 3, 4, 5, 6])
    print(f"no square: inside {near:.3f}, past the limit {far:.3f}, mean error past it {bias:+.0f}")
    near, far, bias = averaged(hinge=True)
    print(f"with the true bend: inside {near:.3f}, past the limit {far:.3f}, mean error past it {bias:+.0f}")
    print("limit  inside  past  mean error")
    for limit, near, far, bias in limits():
        print(f"{limit:5.2f} {near:7.3f} {far:5.3f} {bias:+9.0f}")
