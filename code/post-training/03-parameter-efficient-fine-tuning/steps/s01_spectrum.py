import torch
from lab.base_model import base_model
from lab.sft import example, finetune
from lab.tasks import make_tasks


def rank_for(change, share=0.9):
    """How many singular directions hold `share` of the squared size of a matrix."""
    s = torch.linalg.svdvals(change)
    energy = (s**2).cumsum(0) / (s**2).sum()
    return int((energy < share).sum()) + 1, s


torch.set_num_threads(1)
model, tok = base_model("small")
before = {name: p.detach().clone() for name, p in model.named_parameters()}
finetune(model, [example(tok, t) for t in make_tasks(3000, seed=101)], steps=1500, seed=1)

print("matrix                             shape     rank for 90%   largest singular values")
for name, p in model.named_parameters():
    if name.startswith("blocks") and p.dim() == 2:
        r90, s = rank_for(p.detach() - before[name])
        print(f"{name:<34} {p.shape[0]:>3}x{p.shape[1]:<3}  {r90:>6} of {len(s):<3}   "
              + " ".join(f"{v:.3f}" for v in s[:4]))
torch.manual_seed(0)
r90, _ = rank_for(torch.randn(64, 64))
print(f"a random 64x64 matrix, for scale: rank for 90% {r90}")
