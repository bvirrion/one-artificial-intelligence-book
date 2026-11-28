"""Exercise 4: the loss's forward and backward on 1,024 positions, against the vocabulary size, beside a matrix
product that makes the same logits from d = 64 features."""
import torch
import torch.nn.functional as F
from lab.timing import measure

torch.manual_seed(0)
for n_v in (128, 528, 2048, 8192):
    feats = torch.randn(1024, 64)
    w = torch.randn(64, n_v, requires_grad=True)
    target = torch.randint(n_v, (1024,))
    logits = (feats @ w).detach().requires_grad_()

    def loss_only(logits=logits, target=target):
        F.cross_entropy(logits, target).backward()

    def product_only(feats=feats, w=w):
        (feats @ w).sum().backward()

    tl, tp = measure(loss_only, 20, 3).median, measure(product_only, 20, 3).median
    flops_loss, flops_product = 3 * 3 * 1024 * n_v, 2 * 2 * 1024 * 64 * n_v  # w alone gets a gradient
    print(f"n_v={n_v:5d}: loss {tl * 1e3:6.3f} ms, product {tp * 1e3:6.3f} ms, ratio {tl / tp:4.2f}; "
          f"GFLOP/s loss {flops_loss / tl / 1e9:4.1f}, product {flops_product / tp / 1e9:5.1f}")
