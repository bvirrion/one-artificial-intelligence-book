import numpy as np
from s06_validation import choose_degree, mse, sample

rng = np.random.default_rng(4)
results = {"as sampled": [], "sorted by x": []}
for _ in range(200):
    x, y = sample(30, rng)
    x_test, y_test = sample(1000, rng)
    order = np.argsort(x)
    for name, index in (("as sampled", np.arange(30)), ("sorted by x", order)):
        degree, score = choose_degree(x[index], y[index])
        fit = np.polyfit(x, y, degree)
        results[name].append((degree, score, mse(fit, x_test, y_test)))
print("200 datasets, medians")
print("split        degree  validation  test")
for name, rows in results.items():
    degree, score, test = np.median(rows, axis=0)
    print(f"{name:12s} {degree:6.0f} {score:11.4f} {test:7.4f}")
