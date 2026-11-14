import torch
from toy import Toy, train

importance = 0.9 ** torch.arange(20.0)
sparsity = torch.tensor([0.0, 0.7, 0.9, 0.97, 0.99, 0.999])
model = Toy(instances=len(sparsity), n=20, m=5)  # six models, one per sparsity
loss = train(model, sparsity, importance)
norms = model.W.detach().norm(dim=1)
print("sparsity  stored  loss       norms of features 0-19")
for s, ls, nr in zip(sparsity, loss, norms, strict=True):
    print(f"{s:8.3f}  {(nr > 0.5).sum().item():6d}  {ls:.5f}  " + "".join(
        "#" if v > 0.5 else "." for v in nr))
