"""Exercise 7: gradient norm per block at the start, 8 and 44 layers without normalisation, plain and residual."""
import torch
from lab.images import load_fashion
from lab.nets import ResidualBlock, init_kaiming, small_resnet
from torch.nn import functional as F

train_x, train_y, _, _ = load_fashion()
x, y = F.avg_pool2d(train_x[:256], 2), train_y[:256]
for plain, n, kaiming in ((p, n, k) for p in (True, False) for n in (1, 7) for k in (False, True)):
    torch.manual_seed(0)
    model = small_resnet(n, width=8, plain=plain, norm=False)
    if kaiming:
        init_kaiming(model)
    out = model(x)
    F.cross_entropy(out, y).backward()
    norms = [sum(p.grad.norm() ** 2 for p in b.parameters() if p.grad is not None).sqrt().item()
             for b in model if isinstance(b, ResidualBlock)]
    kind = f"{'plain' if plain else 'residual'} {6 * n + 2:2d} {'Kaiming' if kaiming else 'default'}"
    print(f"{kind:19s}: logits std {out.std():.1e}; block gradients, first {norms[0]:.1e},"
          f" middle {norms[len(norms) // 2]:.1e}, last {norms[-1]:.1e}")
