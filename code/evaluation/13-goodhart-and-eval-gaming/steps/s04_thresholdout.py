import numpy as np
from reuse import analyst, datasets

KS = (10, 50, 100, 200, 300)
runs = {"standard holdout": [], "thresholdout": []}
for seed in range(5):
    sets = datasets(seed)
    runs["standard holdout"].append(analyst(sets, KS, reuse=False, seed=seed))
    runs["thresholdout"].append(analyst(sets, KS, reuse=True, seed=seed))
print("no signal: 4000 variables, 4000 rows per set, mean of 5 draws")
for name, rows in runs.items():
    mean = np.mean(rows, axis=0)                     # (k, [train, reported, fresh])
    print(f"{name}\n   k  training  reported  fresh")
    for k, (train, said, fresh) in zip(KS, mean, strict=True):
        print(f"{k:>4}  {train:8.3f}  {said:8.3f}  {fresh:5.3f}")
