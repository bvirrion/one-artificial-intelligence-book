import math
import statistics
import sys
from pathlib import Path

import torch
from lab import checks

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from alt import CFG, AltGPT, run, trained  # noqa: E402

torch.manual_seed(0)
model = AltGPT(CFG, "rwkv")
checks.assert_causal(model, CFG.vocab_size, length=16)
mixer = sum(p.numel() for p in model.blocks[0].attention.parameters())
vals = [run(seed, "rwkv")["val"] for seed in (1, 2, 3)]
seeds = "  ".join(f"{v:.3f}" for v in vals)
mean = statistics.mean(vals)
print(f"rwkv: mixer {mixer:,} parameters, causal; val {seeds}, mean {mean:.3f}")

for name, m in (("initial", model), ("trained", trained(1, "rwkv"))):
    for i, block in enumerate(m.blocks):
        half_life = math.log(2) / block.attention.log_w.detach().exp()  # in tokens
        q = torch.quantile(half_life, torch.tensor([0.0, 0.5, 1.0])).tolist()
        print(f"{name} block {i + 1}: half-lives min {q[0]:.2f}, median {q[1]:.2f}, "
              f"max {q[2]:.2f}")
