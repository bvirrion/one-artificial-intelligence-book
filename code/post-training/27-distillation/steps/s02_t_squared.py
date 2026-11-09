import torch
import torch.nn.functional as F
from lab.base_model import base_model
from lab.corpus import batch, load_corpus
from lab.distill import distill_loss

teacher, _ = base_model("base")
# any student will do: we only measure gradients on its logits
student, _ = base_model("small")
x, y = batch(load_corpus().val, 64, 16, torch.Generator().manual_seed(1))
with torch.no_grad():
    t, s0 = teacher(x), student(x)
s = s0.clone().requires_grad_()
F.cross_entropy(s.flatten(0, 1), y.flatten()).backward()
print(f"hard term: gradient norm {s.grad.norm():.4f}")
for T in (1, 2, 4, 8):
    norms = []
    for t_squared in (True, False):
        s = s0.clone().requires_grad_()
        distill_loss(s, t, T=T, alpha=1.0, t_squared=t_squared).backward()
        norms.append(s.grad.norm().item())
    print(f"soft term, T={T}: with T^2 {norms[0]:.4f}   without {norms[1]:.5f}   ratio "
          f"{norms[0] / norms[1]:.0f}")
