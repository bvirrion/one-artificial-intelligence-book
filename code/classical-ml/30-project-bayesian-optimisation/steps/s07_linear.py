import numpy as np
from s01_objective import settings
from s02_random import MARKS, random_search

if __name__ == "__main__":
    print("random search, 10 seeds of 40 tries; best CV AUC so far, mean over seeds")
    print("scales    " + "".join(f"{m:8d}" for m in MARKS) + "   tries at AUC 0.5")
    for log in (True, False):
        runs = [random_search(seed, log=log) for seed in range(10)]
        best = np.array([np.maximum.accumulate(v) for _, v in runs])
        v = np.concatenate([v for _, v in runs])
        print(f"{'log' if log else 'linear':8s}  " + "".join(f"{best[:, m - 1].mean():8.4f}" for m in MARKS)
              + f"   {np.mean(v == 0.5):16.1%}")
    U = np.concatenate([u for u, _ in runs])
    drawn = [settings(u, log=False) for u in U]
    for name in ("learning_rate", "min_child_weight", "reg_lambda"):
        x = np.array([d[name] for d in drawn])
        print(f"linear {name}: {np.mean(x < x.max() / 10):.0%} of the 400 draws below a tenth of the top,"
              f" smallest {x.min():.3g}")
