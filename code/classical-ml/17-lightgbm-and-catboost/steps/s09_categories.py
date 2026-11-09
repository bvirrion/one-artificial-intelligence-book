import lightgbm as lgb
import numpy as np
import pandas as pd


def table(n, seed):
    """Generated: one number and a city of 30 values; the label flips for an arbitrary third of the cities."""
    rng = np.random.default_rng(seed)
    cities = np.array([f"city{i:02d}" for i in range(30)])
    city = rng.choice(cities, n)
    flips = np.isin(city, cities[np.random.default_rng(99).permutation(30)[:10]])
    size = rng.normal(size=n)
    y = ((size > 0) ^ flips).astype(int)
    y = np.where(rng.random(n) < 0.05, 1 - y, y)  # planted: 5 percent label noise
    return pd.DataFrame({"size": size, "city": pd.Categorical(city, categories=cities)}), y


if __name__ == "__main__":
    A, ya = table(1000, 0)
    B, yb = table(5000, 1)
    encodings = {
        "category dtype": (A, B),
        "integer codes": (A.assign(city=A["city"].cat.codes), B.assign(city=B["city"].cat.codes)),
        "one-hot": (pd.get_dummies(A, columns=["city"]), pd.get_dummies(B, columns=["city"])),
    }
    print("encoding         columns  test accuracy, 20 trees of 4 leaves  of 31 leaves")
    for name, (EA, EB) in encodings.items():
        scores = []
        for leaves in (4, 31):
            model = lgb.LGBMClassifier(n_estimators=20, num_leaves=leaves, n_jobs=1, verbose=-1).fit(EA, ya)
            scores.append(np.mean(model.predict(EB) == yb))
        print(f"{name:16s} {EA.shape[1]:7d} {scores[0]:24.3f} {scores[1]:23.3f}")
