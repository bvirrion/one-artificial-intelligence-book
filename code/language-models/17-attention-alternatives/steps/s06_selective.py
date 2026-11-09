import statistics
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from lab import checks
from lab.corpus import load_corpus

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from alt import CFG, AltGPT, run, trained  # noqa: E402

torch.manual_seed(0)
model = AltGPT(CFG, "selective")
checks.assert_causal(model, CFG.vocab_size, length=16)
mixer = sum(p.numel() for p in model.blocks[0].attention.parameters())
vals = [run(seed, "selective")["val"] for seed in (1, 2, 3)]
seeds = "  ".join(f"{v:.3f}" for v in vals)
mean = statistics.mean(vals)
print(f"selective: mixer {mixer:,} parameters, causal; val {seeds}, mean {mean:.3f}")

model = trained(1, "selective")
layer, norm = model.blocks[0].attention, model.blocks[0].norm1
with torch.no_grad():
    u = layer.inp(norm(model.token.weight))  # block 1 sees the token alone
    step = F.softplus(layer.step_size(u)).mean(-1)  # one step size per token
order, tok = step.argsort(), load_corpus().tok
print(f"block 1 step size over {len(step)} tokens: {step.min():.2f} to {step.max():.2f}")
ends = (("largest (forget most)", order[-6:].flip(0)), ("smallest (keep most) ", order[:6]))
for name, ids in ends:
    print(f"{name}:", "  ".join(repr(tok.token_text(i)) for i in ids.tolist()))
