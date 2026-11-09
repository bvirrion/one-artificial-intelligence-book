"""The weekend problem: the strength that minimises risk, the one 5-fold picks, and the excess between them."""
import common  # noqa: F401
import numpy as np
from s01_explode import powers, predict, sample
from s02_ridge import ridge

GRID = np.logspace(-3, 2.5, 23)


def risk_curve(n=25, datasets=2000, seed=0):
    rng = np.random.default_rng(seed)
    grid = np.linspace(0, 1, 101)
    X_grid, truth = powers(grid), np.sin(2 * np.pi * grid)
    total = np.zeros(GRID.size)
    for _ in range(datasets):
        x, y = sample(n, rng)
        X = powers(x)
        scale = X.std(axis=0)
        for i, strength in enumerate(GRID):
            total[i] += np.mean((predict(*ridge(X / scale, y, strength), X_grid / scale) - truth) ** 2)
    return total / datasets + 0.0625


def five_fold(x, y):
    X = powers(x)
    scale = X.std(axis=0)
    Z = X / scale
    fold = np.arange(len(y)) % 5
    errors = np.zeros(GRID.size)
    for k in range(5):
        for i, strength in enumerate(GRID):
            w, b = ridge(Z[fold != k], y[fold != k], strength)
            errors[i] += np.sum((predict(w, b, Z[fold == k]) - y[fold == k]) ** 2)
    return int(np.argmin(errors))


def audit(n=25, datasets=100, seed=1):
    curve = risk_curve(n=n)
    rng = np.random.default_rng(seed)
    grid = np.linspace(0, 1, 101)
    X_grid, truth = powers(grid), np.sin(2 * np.pi * grid)
    excess, choices = [], []
    best = int(np.argmin(curve))
    for _ in range(datasets):
        x, y = sample(n, rng)
        X = powers(x)
        scale = X.std(axis=0)
        pick = five_fold(x, y)
        choices.append(GRID[pick])
        err = [np.mean((predict(*ridge(X / scale, y, GRID[i]), X_grid / scale) - truth) ** 2) for i in (pick, best)]
        excess.append(err[0] - err[1])
    return curve, best, np.array(choices), np.array(excess)


def edges(strength=0.01, n=25, datasets=2000, seed=0):
    """At a weak penalty, do the worst datasets have a gap at the edge of the unit interval?"""
    rng = np.random.default_rng(seed)
    grid = np.linspace(0, 1, 101)
    X_grid, truth = powers(grid), np.sin(2 * np.pi * grid)
    rows = []
    for _ in range(datasets):
        x, y = sample(n, rng)
        X = powers(x)
        scale = X.std(axis=0)
        err = np.mean((predict(*ridge(X / scale, y, strength), X_grid / scale) - truth) ** 2)
        rows.append((err, max(x.min(), 1 - x.max())))
    rows = np.array(rows)
    order = np.argsort(rows[:, 0])
    top = order[-20:]
    return (float(rows[:, 0].mean()), float(np.median(rows[:, 0])), float(rows[top, 1].mean()),
            float(np.median(rows[:, 1])), float(rows[top, 0].sum() / rows[:, 0].sum()))


def floored(floor=0.1, n=25, datasets=100, seed=1):
    """The 5-fold rule, forbidden from going below a floor."""
    curve = risk_curve(n=n)
    rng = np.random.default_rng(seed)
    grid = np.linspace(0, 1, 101)
    X_grid, truth = powers(grid), np.sin(2 * np.pi * grid)
    best = int(np.argmin(curve))
    allowed = np.where(GRID >= floor)[0]
    excess = []
    for _ in range(datasets):
        x, y = sample(n, rng)
        X = powers(x)
        scale = X.std(axis=0)
        pick = max(five_fold(x, y), allowed[0])
        err = [np.mean((predict(*ridge(X / scale, y, GRID[i]), X_grid / scale) - truth) ** 2) for i in (pick, best)]
        excess.append(err[0] - err[1])
    return float(np.mean(excess)), float(np.median(excess)), float(np.max(excess))


if __name__ == "__main__":
    for n in (25, 100):
        curve, best, choices, excess = audit(n=n)
        print(f"n {n}: best strength {GRID[best]:.3g}, risk {curve[best]:.4f}")
        print(f"  5-fold median {np.median(choices):.3g}, range {choices.min():.3g} to {choices.max():.3g}")
        print(f"  mean excess risk {excess.mean():+.4f}, median {np.median(excess):+.4f}")
    print("edges", edges())
    print("floored at 0.1", floored())
    _, _, _, excess = audit(n=25)
    print("excess largest", float(excess.max()), "share from the largest", float(excess.max() / excess.sum()))
