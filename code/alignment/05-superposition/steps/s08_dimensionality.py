import torch
from toy import Toy, train

sparsity = torch.tensor([0.0, 0.5, 0.8, 0.9, 0.97, 0.99])
model = Toy(instances=len(sparsity), n=20, m=5, seed=2)
train(model, sparsity, 1.0, steps=10_000)  # equal importance: no feature is favoured
print("sparsity  stored  sum of D   D of the stored features (sorted)")
for s, W in zip(sparsity, model.W.detach(), strict=True):
    norm = W.norm(dim=0)
    unit = W / norm.clamp_min(1e-8)
    D = norm**2 / ((unit.T @ W) ** 2).sum(1)  # each feature's share of a dimension
    kept = D[norm > 0.5].sort(descending=True).values
    print(f"{s:8.2f}  {len(kept):6d}  {D.sum():8.2f}   "
          + " ".join(f"{v:.2f}" for v in kept[:12])
          + (" ..." if len(kept) > 12 else ""))
