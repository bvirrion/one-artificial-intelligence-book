import torch
import torch.nn.functional as F
from digits import TRAIN, X, Y, net
from lab.dp import clip_and_sum, per_example_grads

model = net()
x, y = X[TRAIN[:64]], Y[TRAIN[:64]]  # one batch of 64 training digits
grads = per_example_grads(model, F.cross_entropy, x, y)  # {name: (64, *shape)}
size = sum(p.numel() for p in model.parameters())
total, norms = clip_and_sum(grads, clip=1.0)
print(f"{size} parameters; per-example gradient norms from {norms.min():.2f}"
      f" to {norms.max():.2f}, median {norms.median():.2f}")
print(f"clipped to norm 1.0: {int((norms > 1).sum())} of {len(norms)} digits")
signal = torch.sqrt(sum(g.pow(2).sum() for g in total.values()))
noise = torch.randn(size, generator=torch.Generator().manual_seed(0))  # sigma 1 x clip 1
print(f"sum of the clipped gradients: norm {signal:.2f}; the noise: norm {noise.norm():.2f}")
