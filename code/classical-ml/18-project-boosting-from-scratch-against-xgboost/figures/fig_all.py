"""Figure data for chapter 18: our booster against XGBoost, grid against random search, a waterfall, tables."""
import itertools
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
OUT = HERE.parents[2] / "figdata" / "classical-ml" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)

import xgboost as xgb  # noqa: E402
from s02_binner_fixed import Binner, table  # noqa: E402
from s05_booster import boost, predict_margin  # noqa: E402
from s06_acceptance import SETTINGS, library  # noqa: E402
from s08_search import GRID, cv_auc, random_settings  # noqa: E402


def lines(name):
    return (HERE / "outputs" / f"{name}.txt").read_text(encoding="utf8").splitlines()


def agreement():
    X, y = table()
    Xa, Xb, ya = X[:4000], X[4000:], y[:4000]
    binner = Binner().fit(Xa)
    trees, ours = boost(binner.transform(Xa), ya)
    _, first_draft = boost(binner.transform(Xa), ya, hessian=np.ones_like)
    m_lib, _ = library(Xa, ya, Xb, **SETTINGS)
    m_ours = predict_margin(trees, binner.transform(Xb))
    rows = np.random.default_rng(0).choice(len(m_lib), 400, replace=False)  # 400 of the 2 000 test rows
    np.savetxt(OUT / "scatter.csv", np.c_[m_ours[rows], m_lib[rows]], delimiter=",", header="ours,xgb",
               comments="", fmt="%.4f")
    params = {"objective": "binary:logistic", "tree_method": "hist", "eta": 0.3, "max_depth": 3, "lambda": 1.0,
              "base_score": 0.5, "nthread": 1, "eval_metric": "logloss"}
    record = {}
    train = xgb.DMatrix(Xa, label=ya, nthread=1)
    xgb.train(params, train, 100, evals=[(train, "train")], evals_result=record, verbose_eval=False)
    np.savetxt(OUT / "curves.csv", np.c_[np.arange(1, 101), ours, first_draft, record["train"]["logloss"]],
               delimiter=",", header="round,ours,draft,xgb", comments="", fmt=["%d", "%.5f", "%.5f", "%.5f"])


def search():
    X, y = table()
    Xa, ya = X[:4000], y[:4000]
    grid = [dict(zip(GRID, v, strict=True)) for v in itertools.product(*GRID.values())]
    g = np.maximum.accumulate([cv_auc(Xa, ya, s) for s in grid])
    r = np.maximum.accumulate([cv_auc(Xa, ya, s) for s in random_settings(32)])
    with open(OUT / "search.csv", "w", encoding="utf8") as f:
        f.write("k,grid,random\n")
        for k in range(32):
            f.write(f"{k + 1}," + (f"{g[k]:.5f}" if k < 16 else "nan") + f",{r[k]:.5f}\n")


def waterfall():
    text = "\n".join(lines("s10_shapley"))
    phi = [float(v) for v in re.search(r"Shapley values: (.*)", text).group(1).split(", ")]
    base = float(re.search(r"E\[f\] = ([-\d.]+)", text).group(1))
    names = ["alcohol", "volatile acidity", "sulphates", "chlorides"]
    with open(OUT / "waterfall.csv", "w", encoding="utf8") as f:
        f.write("k,name,start,end,du\n")
        start = base
        for k, (name, p) in enumerate(zip(names, phi, strict=True)):
            f.write(f"{k},{name},{start:.4f},{start + p:.4f},{p:.4f}\n")
            start += p
    (OUT / "waterfall_base.csv").write_text(f"base,final\n{base:.4f},{start:.4f}\n", encoding="utf8")


def tables():
    with open(OUT / "tables.csv", "w", encoding="utf8") as f:
        f.write("k,name,net,netlow,nethigh,tree,treelow,treehigh\n")
        for k, line in enumerate(lines("s16_rotate_and_noise")[3:]):
            name = line[:22].strip()
            nums = [float(v) for v in re.findall(r"\d\.\d{4}", line)]
            f.write(f"{k},{name}," + ",".join(f"{v:.4f}" for v in nums) + "\n")


if __name__ == "__main__":
    agreement()
    search()
    waterfall()
    tables()
