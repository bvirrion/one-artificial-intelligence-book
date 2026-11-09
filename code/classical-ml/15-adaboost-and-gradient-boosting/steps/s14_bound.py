import numpy as np
from s02_by_hand import adaboost, score
from s03_rounds import disc

Xa, ya = disc(1000, 0)
rules, alphas, errors = adaboost(Xa, ya, 400)
bound = np.cumprod(2 * np.sqrt(errors * (1 - errors)))
gamma_bound = np.exp(-2 * np.cumsum((0.5 - errors) ** 2))
print("rounds  train error  product bound  exp(-2 sum gamma^2)")
for t in (1, 10, 50, 100, 200, 400):
    train = np.mean(np.sign(score(rules[:t], alphas[:t], Xa)) != ya)
    print(f"{t:6d} {train:12.3f} {bound[t - 1]:14.4f} {gamma_bound[t - 1]:20.4f}")
print(f"first round where the bound is below one row in {len(ya)}: {int(np.argmax(bound < 1 / len(ya))) + 1}"
      if (bound < 1 / len(ya)).any() else f"the bound stays above 1/{len(ya)} for 400 rounds")
