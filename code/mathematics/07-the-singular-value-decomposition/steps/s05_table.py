"""A table of counts from chapter 2 is a tall rectangle. The shapes that come back."""
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
words = re.findall(r"[a-z]+", (ROOT / "data/language-models/one_course_sample.txt").read_text(encoding="utf8").lower())
rows = ["acid", "acids", "sugars", "energy", "star", "water"]
columns = ["amino", "chain", "light"]
table = np.zeros((6, 3))
for t, w in enumerate(words):
    if w in rows:
        for c in words[max(0, t - 2) : t] + words[t + 1 : t + 3]:
            if c in columns:
                table[rows.index(w), columns.index(c)] += 1
print(table)
U, S, Vh = np.linalg.svd(table, full_matrices=False)
print("thin:", U.shape, S.shape, Vh.shape)
print("rebuilt, largest gap:", np.abs((U * S) @ Vh - table).max())
U, S, Vh = np.linalg.svd(table)
print("full:", U.shape, S.shape, Vh.shape)
print("S:", S.round(3))
