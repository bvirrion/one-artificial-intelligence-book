from collections import Counter

from lab.base_model import base_model
from probe_data import POSITIONS, SITES, features, labels, windows

model, tok = base_model("base")
w = windows()  # four windows of 129 tokens per validation document
x = features(model, w)  # the residual stream at 32 positions of each window
y = labels(w, "domain")
print(f"{len(w['ids'])} windows from {len(w['doc'].unique())} documents, "
      f"{len(POSITIONS)} positions each: {len(y)} rows")
print(f"sites {', '.join(SITES)}: each {tuple(x['embed'].shape)}")
counts = Counter(y.tolist())
print("rows per domain:", "  ".join(f"{w['names'][k]} {counts[k]}" for k in sorted(counts)))
