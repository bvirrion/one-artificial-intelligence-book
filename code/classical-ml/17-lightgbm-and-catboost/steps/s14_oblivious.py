import json
import tempfile
from pathlib import Path

import numpy as np
from catboost import CatBoostClassifier
from sklearn.datasets import load_breast_cancer

X, y = load_breast_cancer(return_X_y=True)
model = CatBoostClassifier(iterations=50, depth=4, thread_count=1, random_seed=0, verbose=0,
                           allow_writing_files=False).fit(X, y)
with tempfile.TemporaryDirectory() as folder:
    model.save_model(str(Path(folder) / "model.json"), format="json")
    trees = json.loads((Path(folder) / "model.json").read_text())["oblivious_trees"]
print(f"{len(trees)} trees; questions per tree {sorted({len(t['splits']) for t in trees})};"
      f" leaves per tree {sorted({len(t['leaf_values']) for t in trees})}")
margin = np.zeros(len(y))
for tree in trees:  # one question per level, the same for every node: the answers are the bits of the leaf index
    index = np.zeros(len(y), dtype=int)
    for level, split in enumerate(tree["splits"]):
        index += (X[:, split["float_feature_index"]] > split["border"]).astype(int) << level
    margin += np.array(tree["leaf_values"])[index]
library = model.predict(X, prediction_type="RawFormulaVal")
print(f"by hand against the library, largest margin difference: {np.abs(margin - library).max():.1e}")
print(f"comparisons per row: {sum(len(t['splits']) for t in trees)}, one per level of each tree")
