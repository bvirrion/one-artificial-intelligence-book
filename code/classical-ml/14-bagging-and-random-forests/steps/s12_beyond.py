import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression

rng = np.random.default_rng(0)
x = rng.uniform(0, 10, 500)
y = 2 * x + rng.normal(0, 1, 500)  # a straight line with noise, seen only for x in [0, 10]
forest = RandomForestRegressor(n_estimators=200, random_state=0).fit(x[:, None], y)
line = LinearRegression().fit(x[:, None], y)
trees = np.array([t.predict(np.array([[5.0], [15.0], [30.0]])) for t in forest.estimators_])
print("    x   truth  forest  line   spread of the trees")
for k, q in enumerate((5.0, 15.0, 30.0)):
    guess, straight = forest.predict([[q]])[0], line.predict([[q]])[0]
    print(f"{q:5.0f} {2 * q:7.1f} {guess:7.1f} {straight:5.1f} {trees[:, k].std():9.2f}")
