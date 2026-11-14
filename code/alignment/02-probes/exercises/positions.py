"""Exercise 4: the domain probe at resid.3, at positions with little and with much text before them."""
import sys
from pathlib import Path

import torch
from lab.base_model import base_model
from lab.interp import run_with_cache
from lab.probe import linear_probe

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from probe_data import windows  # noqa: E402

model, tok = base_model("base")
w = windows()
with torch.no_grad():
    stream = torch.cat([run_with_cache(model, w["ids"][i:i + 64, :128], ["resid.3"])[1]["resid.3"]
                        for i in range(0, len(w["ids"]), 64)])
docs = w["doc"].unique()
held = docs[torch.randperm(len(docs), generator=torch.Generator().manual_seed(2))][: len(docs) // 3]
test_win = torch.isin(w["doc"], held)
print("positions   tokens before   domain probe accuracy (document split)")
for lo, hi in ((0, 8), (8, 16), (16, 32), (32, 64), (64, 128)):
    pos = torch.arange(lo, hi, max(1, (hi - lo) // 8))  # eight positions per range
    x = stream[:, pos].flatten(0, 1)
    y = w["domain"].repeat_interleave(len(pos))
    test = test_win.repeat_interleave(len(pos))
    acc = linear_probe(x[~test], y[~test], x[test], y[test])
    print(f"{lo:3d}-{hi - 1:<5d}  {lo:6d} to {hi - 1:<5d}  {acc:.3f}")
