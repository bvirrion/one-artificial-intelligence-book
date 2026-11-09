import lightgbm as lgb
import numpy as np
import pandas as pd

rng = np.random.default_rng(0)
# Generated: a table with a city name stored as text, as it arrives from a file.
cities = np.array(["Lyon", "Porto", "Gent", "Pune", "Oran", "Solo"])
df = pd.DataFrame({"size": rng.normal(size=600), "city": rng.choice(cities, 600)})
y = ((df["size"] > 0) ^ df["city"].isin(["Lyon", "Pune"])).astype(int)
print(df.dtypes.to_dict())
lgb.LGBMClassifier(n_jobs=1, verbose=-1).fit(df, y)
