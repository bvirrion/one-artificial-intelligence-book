import sys
from pathlib import Path

import torch
from lab.ddp import digest
from lab.gpt import GPT
from lab.modern import ModernConfig, ModernGPT

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from harness import CHANGES, config  # noqa: E402

torch.manual_seed(1)
lab = GPT(ModernConfig(528, 64, 4, 2, 64))
torch.manual_seed(1)
plain = ModernGPT(config(()))
print(f"lab GPT digest {digest(lab)}   ModernGPT, plain choices, digest {digest(plain)}")


def size(model):
    return sum(p.numel() for p in model.parameters())


print(f"{'choices':24s} {'parameters':>10s}  {'change':>7s}")
for changes in [()] + [(c,) for c in CHANGES] + [tuple(CHANGES)]:
    model = ModernGPT(config(changes))
    label = "all five" if len(changes) == 5 else (changes or ("plain",))[0]
    print(f"{label:24s} {size(model):10,d}  {size(model) - size(plain):+7,d}")
