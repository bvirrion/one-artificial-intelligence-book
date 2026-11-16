"""Exercise 7: the trained DiT's held-out loss with its position embeddings in place and
shuffled among the tokens, in three bands of steps."""
import _path  # noqa: F401
import torch
from lab.images import load_fashion
from s03_no_skip import loss_by_t
from s07_dit import dit

model = dit("dit-p4")[0]
x0 = load_fashion()[2][:2000] * 2 - 1
bands = ((1, 10), (41, 60), (91, 100))
print("band:      " + "".join(f"{lo:>5}-{hi:<5}" for lo, hi in bands).rstrip())
print("in place   " + "".join(f"{v:11.4f}" for v in loss_by_t(model, x0, bands)))
with torch.no_grad():
    order = torch.randperm(model.tokens, generator=torch.Generator().manual_seed(0))
    model.pos.copy_(model.pos[:, order])
print("shuffled   " + "".join(f"{v:11.4f}" for v in loss_by_t(model, x0, bands)))
