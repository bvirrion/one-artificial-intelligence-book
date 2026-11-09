"""Figure data for chapter 29: accuracy against labels for three methods; self-training rounds; active against
random with spread; the rows each strategy asked for, on a two-dimensional map."""
import sys
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
OUT = HERE.parents[2] / "figdata" / "classical-ml" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)

from s01_curve import digits, fit, stratified  # noqa: E402
from s02_self_training import self_train  # noqa: E402
from s06_consistency import accuracy, train  # noqa: E402
from s08_active import random_order, run  # noqa: E402
from s09_strategies import margin  # noqa: E402


def save(name, rows, header, fmt="%.4f"):
    np.savetxt(OUT / name, rows, delimiter=",", header=header, comments="", fmt=fmt)


(Xp, yp), (Xt, yt) = digits()

# accuracy against labels: logistic regression, self-training at 0.7, the network with and without consistency
rows = []
for per in (1, 2, 5, 10, 20):
    labs = [stratified(yp, per, s) for s in range(5)]
    sup = np.mean([fit(Xp[lab], yp[lab]).score(Xt, yt) for lab in labs])
    st = np.mean([self_train(Xp, yp, lab, 0.7, Xt=Xt, yt=yt)[0].score(Xt, yt) for lab in labs])
    net = np.mean([accuracy(train(Xp, lab, yp, 0, seed=s), Xt, yt) for s, lab in enumerate(labs)])
    cons = np.mean([accuracy(train(Xp, lab, yp, 1, seed=s), Xt, yt) for s, lab in enumerate(labs)])
    rows.append((10 * per, sup, st, net, cons))
save("methods.csv", np.array(rows), "labels,logistic,selftrain,network,consistency")

# self-training rounds at thresholds 0.7 and 0.95, mean over 10 draws: pseudo-label accuracy, test accuracy
rows = []
labs = [stratified(yp, 2, s) for s in range(10)]
base = np.mean([fit(Xp[lab], yp[lab]).score(Xt, yt) for lab in labs])
hist = {t: np.array([self_train(Xp, yp, lab, t, Xt=Xt, yt=yt)[1] for lab in labs], float) for t in (0.7, 0.95)}
rows.append((0, base, base))
for r in range(5):
    rows.append((r + 1, hist[0.7][:, r, 2].mean(), hist[0.95][:, r, 2].mean()))
save("rounds_test.csv", np.array(rows), "round,test07,test95")
rows = [(r + 1, np.nanmean(hist[0.7][:, r, 1]), np.nanmean(hist[0.95][:, r, 1])) for r in range(5)]
save("rounds_pseudo.csv", np.array(rows), "round,pseudo07,pseudo95")

# margin against random: mean and standard deviation over 10 draws, at every size
curves = {name: np.array([[a for _, a in run(Xp, yp, Xt, yt, f, s)[0]] for s in range(10)])
          for name, f in (("random", random_order), ("margin", margin))}
sizes = [n for n, _ in run(Xp, yp, Xt, yt, random_order, 0)[0]]
save("active.csv", np.column_stack([sizes, curves["random"].mean(0), curves["random"].std(0),
                                    curves["margin"].mean(0), curves["margin"].std(0)]),
     "labels,random,random_sd,margin,margin_sd")

# a map: the pool in two principal components, and the first 60 rows each strategy asked for, draw 0
Z = PCA(2, random_state=0).fit_transform(Xp)
save("pool.csv", np.column_stack([Z[::3], yp[::3]]), "x,y,digit", fmt="%.3f")
for name, f in (("random", random_order), ("margin", margin)):
    chosen = run(Xp, yp, Xt, yt, f, 0, budget=60)[1]
    save(f"chosen_{name}.csv", Z[chosen[10:60]], "x,y", fmt="%.3f")
print("written")
