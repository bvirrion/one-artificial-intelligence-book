"""Figure data for chapter 17: gain kept by bins, target statistics, two tree shapes, and the three libraries."""
import json
import sys
from pathlib import Path

import lightgbm as lgb
import xgboost as xgb

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
sys.path.insert(0, str(HERE / "exercises"))
OUT = HERE.parents[2] / "figdata" / "classical-ml" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)

from bins_lost import main as bins_lost  # noqa: E402
from sklearn.datasets import make_classification  # noqa: E402


def bins():
    with open(OUT / "bins.csv", "w", encoding="utf8") as f:
        f.write("bins,median,worst\n")
        for b, (median, worst, _) in bins_lost().items():
            f.write(f"{b},{median:.4f},{worst:.4f}\n")


def lines(name):
    return (HERE / "outputs" / f"{name}.txt").read_text(encoding="utf8").splitlines()


def statistics():
    """Train and test AUC of each target statistic, read from the captured outputs of s10 to s13."""
    rows = []
    for line in lines("s10_greedy_ts")[2:] + lines("s11_other_ts")[2:5] + lines("s13_catboost")[2:4]:
        parts = line.split()
        rows.append((" ".join(parts[:-2]), parts[-2], parts[-1]))
    ordered = lines("s12_ordered_ts")[-1].replace(",", "").split()
    rows.append(("ordered", ordered[4], ordered[7]))
    names = ["none", "greedy", "hold-out", "5-fold", "leave-one-out", "CatBoost Ordered", "CatBoost Plain", "ordered"]
    with open(OUT / "statistics.csv", "w", encoding="utf8") as f:
        f.write("k,name,train,test\n")
        for k, (name, (_, train, test)) in enumerate(zip(names, rows, strict=True)):
            f.write(f"{k},{name},{train},{test}\n")


def layout(kids, depth, segments, counter):
    """In-order layout: leaves get x = 0, 1, 2 in order; a node sits above the middle of its children."""
    if not kids:
        counter[0] += 1
        return counter[0] - 1
    xs = [layout(k, depth + 1, segments, counter) for k in kids]
    x = sum(xs) / 2
    segments += [(x, -depth, xc, -depth - 1) for xc in xs]
    return x


def lgb_kids(node):
    return [] if "leaf_index" in node else [node["left_child"], node["right_child"]]


def xgb_kids(node):
    return node.get("children", [])


def as_kids(node, kids):
    return [as_kids(k, kids) for k in kids(node)]


def shapes():
    X, y = make_classification(n_samples=2000, n_features=10, n_informative=4, flip_y=0.15, random_state=0)
    leafwise = lgb.LGBMClassifier(n_estimators=1, num_leaves=8, n_jobs=1, verbose=-1).fit(X[:1000], y[:1000])
    depthwise = xgb.train({"objective": "binary:logistic", "max_depth": 3, "nthread": 1},
                          xgb.DMatrix(X[:1000], label=y[:1000], nthread=1), 1)
    trees = {"leafwise": as_kids(leafwise.booster_.dump_model()["tree_info"][0]["tree_structure"], lgb_kids),
             "depthwise": as_kids(json.loads(depthwise.get_dump(dump_format="json")[0]), xgb_kids)}
    for name, tree in trees.items():
        segments = []
        layout(tree, 0, segments, [0])
        with open(OUT / f"{name}.csv", "w", encoding="utf8") as f:
            f.write("x,y\n")
            for x1, y1, x2, y2 in segments:
                f.write(f"{x1},{y1}\n{x2},{y2}\nnan,nan\n")


def libraries():
    """The measured step's own printed table (s15), one file per table, one row per library."""
    files = {}
    for line in lines("s15_three_libraries")[2:]:
        parts = line.split()
        low, high = float(parts[-4]), float(parts[-2])
        key = parts[0].strip(",")
        files.setdefault(key, []).append(f"{parts[-5]},{(low + high) / 2:.5f},{(high - low) / 2:.5f},{parts[-1]}")
    for key, rows in files.items():
        text = "library,mid,half,seconds\n" + "\n".join(rows) + "\n"
        (OUT / f"libraries_{key}.csv").write_text(text, encoding="utf8")


if __name__ == "__main__":
    bins()
    statistics()
    shapes()
    libraries()
