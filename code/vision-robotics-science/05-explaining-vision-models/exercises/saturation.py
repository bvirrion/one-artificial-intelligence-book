"""Exercise 4: a saturating score S(x) = min(x1 + x2, 1) at x = (0.8, 0.8). Gradient against
integrated gradients from (0, 0), with 4, 20 and 100 steps."""
import torch

x = torch.tensor([0.8, 0.8])


def score(z):
    return torch.clamp(z.sum(-1), max=1.0)


z = x.clone().requires_grad_(True)
score(z).backward()
print(f"S(x) = {score(x):.2f}, S(0) = 0; gradient at x {z.grad.tolist()}")
for m in (4, 20, 100):
    total = torch.zeros(2)
    for k in range(m):
        p = ((k + 0.5) / m * x).requires_grad_(True)
        score(p).backward()
        total += p.grad
    ig = total / m * x
    print(f"{m:3d} steps: integrated gradients {[round(v, 4) for v in ig.tolist()]},"
          f" sum {ig.sum():.4f}")
