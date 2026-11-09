import numpy as np
from s01_explode import powers, predict, sample
from s02_ridge import ridge

NOISE = 0.25**2


def decompose(strength, n=25, datasets=500, seed=0, degree=12):
    """Refit on many datasets, then measure on one grid of test points."""
    rng = np.random.default_rng(seed)
    grid = np.linspace(0, 1, 201)
    X_grid, truth = powers(grid, degree), np.sin(2 * np.pi * grid)
    predictions = np.empty((datasets, grid.size))
    error = 0.0
    for d in range(datasets):
        x, y = sample(n, rng)
        X = powers(x, degree)
        predictions[d] = predict(*ridge(X / X.std(axis=0), y, strength), X_grid / X.std(axis=0))
        error += np.mean((predictions[d] - (truth + rng.normal(0, 0.25, grid.size))) ** 2) / datasets
    mean = predictions.mean(axis=0)
    bias2 = np.mean((mean - truth) ** 2)
    variance = np.mean(predictions.var(axis=0))
    return bias2, variance, error


if __name__ == "__main__":
    bias2, variance, error = decompose(0.1)
    print(f"bias^2 {bias2:.4f} + variance {variance:.4f} + noise {NOISE:.4f} = {bias2 + variance + NOISE:.4f}")
    print(f"measured mean squared error on noisy test labels: {error:.4f}")
