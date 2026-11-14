import torch
from lab.assistant import assistant
from lab.interp import logit_difference, patch_sweep
from pairs import POSITION_NAMES, prompt

model, tok = assistant("base")
clean, corrupt = torch.tensor([prompt(tok, "mantle")]), torch.tensor([prompt(tok, "box")])
m, b = tok.encode("m")[0], tok.encode("b")[0]


def metric(logits):
    return logit_difference(logits, m, b)


high, low = metric(model(clean)), metric(model(corrupt))
sites = ["embed", "resid.0", "resid.1", "resid.2", "resid.3"]
grid = patch_sweep(model, clean, corrupt, metric, sites=sites)  # (5 sites, 14 positions)
restored = (grid - low) / (high - low)  # 1: the clean answer back; 0: no effect
print("position  " + "  ".join(f"{s:>7}" for s in sites))
for p, name in enumerate(POSITION_NAMES):
    print(f"{p:2d} {name:<9}" + "  ".join(f"{v:7.2f}" for v in restored[:, p].tolist()))
