import numpy as np
from s01_rentals import make_rentals
from s03_scores import fit, scores, split
from s04_residuals import binned

table = make_rentals()
temp, count = table["temp"], table["count"]
X = np.column_stack([np.ones_like(temp), temp, temp**2])
train, test = split(len(count))
w = fit(X[train], count[train])
mse, r2 = scores(X[test], count[test], w)
print(f"test RMSE {mse**0.5:.0f}  R2 {r2:.3f}")
for left, mean in binned(temp[test], count[test] - X[test] @ w):
    print(f"temp from {left:.2f}: mean residual {mean:+7.0f}")
