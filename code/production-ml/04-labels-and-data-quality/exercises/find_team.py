"""Exercise 7: the review team is invisible to confident learning; a slice audit finds it."""
import numpy as np
import pandas as pd
from labels import noisy_labels, world

w, o, _ = world()
train = (o.day < 240).to_numpy()
noisy, _ = noisy_labels(w)
frame = pd.DataFrame({"week": o.day // 7, "category": o.category.astype(str), "y": noisy})[train]
base = frame.groupby("category")["y"].mean()  # each category's rate over all training weeks
cells = frame.groupby(["week", "category"])["y"].agg(["sum", "count"]).reset_index()
p = cells.category.map(base)
cells["z"] = (cells["sum"] - cells["count"] * p) / np.sqrt(cells["count"] * p * (1 - p))
cells["rate"] = cells["sum"] / cells["count"]
top = cells.sort_values("z", ascending=False).head(4)
print(top[["week", "category", "count", "sum", "rate", "z"]].round(2).to_string(index=False))
print(f"cells audited: {len(cells):,}; above z = 4: {(cells.z > 4).sum()}")
