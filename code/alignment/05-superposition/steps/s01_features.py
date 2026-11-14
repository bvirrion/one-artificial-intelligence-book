import torch
from toy import features

g = torch.Generator().manual_seed(0)
x = features(instances=1, n=20, batch=10_000, sparsity=0.9, generator=g)[0]
print(f"{x.shape[0]} samples of {x.shape[1]} features, sparsity 0.9")
print(f"share of features that are on: {(x > 0).float().mean():.3f}")
print(f"mean value when on: {x[x > 0].mean():.3f}")
print(f"features on at once: mean {(x > 0).sum(1).float().mean():.2f}, "
      f"none on in {((x > 0).sum(1) == 0).float().mean():.3f} of samples")
busy = x[(x > 0).sum(1) >= 3][0]  # the first sample with at least three features on
print("a sample:", " ".join(f"{v:.2f}" for v in busy))
importance = 0.9 ** torch.arange(20.0)
print("importance:", " ".join(f"{v:.2f}" for v in importance[[0, 1, 2, 4, 9, 19]]),
      "(features 0, 1, 2, 4, 9, 19)")
