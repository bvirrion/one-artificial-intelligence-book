"""Model and hardware FLOP utilisation of chapter 1's SMALL step on one core, against the
peak s04 measured, and of a copy whose blocks recompute their forward in the backward pass."""
import copy

import torch
import torch.nn.functional as F
from lab.accounting import flops
from lab.base_model import SMALL
from lab.corpus import batch, load_corpus
from lab.gpt import GPT
from lab.roofline import utilisation
from lab.timing import interleave
from laptop_roof import laptop_roof
from torch.utils.checkpoint import checkpoint

torch.set_num_threads(1)
torch.manual_seed(0)
x, y = batch(load_corpus("sample").train, 64, 16, torch.Generator().manual_seed(0))


class Recomputed(torch.nn.Module):  # keeps the block's input; reruns its forward in backward
    def __init__(self, block):
        super().__init__()
        self.block = block

    def forward(self, h):
        return checkpoint(self.block, h, use_reentrant=False)


def trainer(model):
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

    def step():
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        opt.step()
    return step


plain = GPT(SMALL)
again = copy.deepcopy(plain)
again.blocks = torch.nn.ModuleList(Recomputed(b) for b in again.blocks)
fwd = flops(SMALL, 64, 16)
N = SMALL.layers  # the blocks hold 2 N of the 2 N + 1 norms
blocks = fwd["attention"] + fwd["feed_forward"] + fwd["residuals"]
blocks += fwd["norms"] * 2 * N // (2 * N + 1)
model_flops, peak = 3 * fwd["total"], laptop_roof().peak_flops  # forward once, backward twice
t = interleave({"plain": trainer(plain), "recomputed": trainer(again)}, rounds=9, repeat=5)
p, r = t["plain"].median, t["recomputed"].median
print(f"model FLOPs a step {model_flops:,}; recomputing, the hardware does {blocks:,} more")
print(f"plain step       {p * 1e3:5.1f} ms  MFU {utilisation(model_flops, p, peak):5.1%}")
print(f"recomputed step  {r * 1e3:5.1f} ms  MFU {utilisation(model_flops, r, peak):5.1%}  "
      f"HFU {utilisation(model_flops + blocks, r, peak):5.1%}")
print(f"recomputed / plain {r / p:5.2f}; hardware FLOPs / model FLOPs "
      f"{(model_flops + blocks) / model_flops:5.2f}")
