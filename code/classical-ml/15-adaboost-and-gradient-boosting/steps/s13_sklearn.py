import numpy as np
from s06_residuals import boost_squares, friedman, predict
from sklearn.ensemble import GradientBoostingRegressor

Xa, ya = friedman(2000, 0)
Xb, yb = friedman(2000, 1)
f0, trees = boost_squares(Xa, ya, 300)
model = GradientBoostingRegressor(n_estimators=300, learning_rate=0.1, max_depth=2, criterion="squared_error",
                                  random_state=0).fit(Xa, ya)
same = 0
for t, theirs in enumerate(model.staged_predict(Xb), 1):  # scikit-learn's prediction after each round
    if np.max(np.abs(theirs - predict(f0, trees[:t], Xb))) > 1e-9:
        break
    same = t
ours, theirs = predict(f0, trees, Xb), model.predict(Xb)
print(f"identical to 1e-9 for the first {same} rounds of 300")
print(f"after 300: test MSE ours {np.mean((yb - ours) ** 2):.4f}, scikit-learn {np.mean((yb - theirs) ** 2):.4f},"
      f" largest difference {np.max(np.abs(ours - theirs)):.3f}")
