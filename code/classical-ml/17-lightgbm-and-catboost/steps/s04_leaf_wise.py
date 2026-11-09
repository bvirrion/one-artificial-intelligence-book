import lightgbm as lgb
from sklearn.datasets import make_classification
from sklearn.metrics import roc_auc_score


def depth(node):
    return 0 if "leaf_index" in node else 1 + max(depth(node["left_child"]), depth(node["right_child"]))


# Generated: a small noisy table.
X, y = make_classification(n_samples=2000, n_features=10, n_informative=4, flip_y=0.15, random_state=0)
Xa, Xb, ya, yb = X[:1000], X[1000:], y[:1000], y[1000:]
print("num_leaves  max_depth  min_data_in_leaf  deepest tree  test AUC")
for leaves, max_depth, min_data in ((255, -1, 1), (255, -1, 20), (255, 8, 20), (31, -1, 20), (31, 5, 20)):
    model = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.1, num_leaves=leaves, max_depth=max_depth,
                               min_child_samples=min_data, n_jobs=1, random_state=0, verbose=-1).fit(Xa, ya)
    trees = model.booster_.dump_model()["tree_info"]
    deepest = max(depth(t["tree_structure"]) for t in trees)
    auc = roc_auc_score(yb, model.predict_proba(Xb)[:, 1])
    print(f"{leaves:10d} {max_depth:10d} {min_data:17d} {deepest:13d} {auc:9.3f}")
