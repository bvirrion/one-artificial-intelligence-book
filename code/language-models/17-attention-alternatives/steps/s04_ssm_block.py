import statistics
import sys
from pathlib import Path

import torch
from lab import checks

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from alt import CFG, AltGPT, run  # noqa: E402

print("mixer      mixer params  model params  causal   val, seeds 1 to 3      mean")
for kind in ("attention", "ssm"):
    torch.manual_seed(0)
    model = AltGPT(CFG, kind)
    checks.assert_causal(model, CFG.vocab_size, length=16)
    mixer = sum(p.numel() for p in model.blocks[0].attention.parameters())
    total = sum(p.numel() for p in model.parameters())
    vals = [run(seed, kind)["val"] for seed in (1, 2, 3)]
    seeds = "  ".join(f"{v:.3f}" for v in vals)
    mean = statistics.mean(vals)
    print(f"{kind:10s} {mixer:12,} {total:13,}  passed   {seeds}   {mean:.3f}")
