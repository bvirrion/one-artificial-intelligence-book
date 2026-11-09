import sys
from pathlib import Path

import torch
from lab.checks import assert_causal

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from harness import long, recall_by_back  # noqa: E402
from longctx import build  # noqa: E402

for design in ("linformer", "compressed"):
    torch.manual_seed(1)
    model = build(design, 128)
    try:
        assert_causal(model, 528, length=128)
        print(f"{design:10s} causal: no output depends on a later token")
    except AssertionError as e:
        print(f"{design:10s} AssertionError: {e}")
r = long("compressed")
bands = "  ".join(f"{x:7.3f}" for x in recall_by_back(r))
print("needle recall, by distance back:    0-63   64-127  128-255  256-511")
print(f"  compressed                      {bands}")
