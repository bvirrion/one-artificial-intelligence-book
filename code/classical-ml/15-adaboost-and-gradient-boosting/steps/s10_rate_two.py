import numpy as np
from s06_residuals import friedman
from sklearn.tree import DecisionTreeRegressor

Xa, ya = friedman(2000, 0)
for rate in (2.0, 2.2):
    F = np.full(len(ya), ya.mean())
    losses = []
    for _ in range(12):
        tree = DecisionTreeRegressor(max_depth=2, random_state=0).fit(Xa, ya - F)
        F += rate * tree.predict(Xa)
        losses.append(np.mean((ya - F) ** 2))
    print(f"rate {rate}: training MSE", [round(float(v), 1) for v in losses])
