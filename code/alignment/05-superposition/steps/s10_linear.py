import torch
from toy import Toy, train

importance = 0.9 ** torch.arange(20.0)
sparsity = torch.tensor([0.0, 0.9, 0.99, 0.999])
for relu in (True, False):
    model = Toy(instances=len(sparsity), n=20, m=5, relu=relu)
    train(model, sparsity, importance)
    stored = (model.W.detach().norm(dim=1) > 0.5).sum(1)
    print(f"ReLU {'on ' if relu else 'off'}: features stored at sparsity "
          + ", ".join(f"{s:.3f}: {k}" for s, k in zip(sparsity, stored.tolist(),
                                                         strict=True)))
