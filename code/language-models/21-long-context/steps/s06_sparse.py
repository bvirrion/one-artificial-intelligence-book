import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from harness import LONG, long, recall_by_back  # noqa: E402
from longctx import allowed  # noqa: E402

T = LONG["T"]
print(f"keys each design lets a query read, T = {T}, w = 64, c = 8")
for design in ("full", "window", "sparse"):
    ok = allowed(design, T)
    two = (ok.float() @ ok.float()) > 0  # through two layers: i reads k, which read j
    print(f"  {design:7s} last query {ok[-1].sum():3d} keys, {two[-1].sum():3d} through two"
          f" layers; {ok.sum() / T:5.1f} a query on average")
cells = torch.nonzero(allowed("sparse", T)[-1]).flatten().tolist()
print("  sparse, last query, keys outside its window:", cells[:9], "...")
r = long("sparse")
bands = "  ".join(f"{x:7.3f}" for x in recall_by_back(r))
print("needle recall, by distance back:    0-63   64-127  128-255  256-511")
print(f"  sparse                          {bands}")
