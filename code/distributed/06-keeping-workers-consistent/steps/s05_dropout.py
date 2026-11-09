import torch
import torch.nn.functional as F

D, H, N, WORLD, DRAWS = 16, 64, 256, 4, 400
torch.manual_seed(0)
x = torch.randn(N, D)
y = torch.sin(x @ torch.randn(D, 1) / 4)
model = torch.nn.Sequential(torch.nn.Linear(D, H), torch.nn.Tanh(), torch.nn.Dropout(0.5), torch.nn.Linear(H, 1))


def mean_gradient(seeds):
    """The mean over ranks of each rank's gradient on its quarter of the batch; rank r seeds its masks with seeds[r]."""
    total = 0
    for r, (xs, ys) in enumerate(zip(x.chunk(WORLD), y.chunk(WORLD), strict=True)):
        torch.manual_seed(seeds[r])
        model.zero_grad()
        F.mse_loss(model(xs), ys).backward()
        total = total + torch.cat([p.grad.flatten() for p in model.parameters()])
    return total / WORLD


spread = {}
for name, seeds in [("one seed on every rank", lambda k: [k] * WORLD),
                    ("a seed per rank", lambda k: [WORLD * k + r for r in range(WORLD)])]:
    grads = torch.stack([mean_gradient(seeds(k)) for k in range(DRAWS)])
    spread[name] = grads.std(0).norm().item()
    print(f"{name:23s}: the mean gradient varies by {spread[name]:.4f} from one draw of masks to the next")
print(f"ratio {spread['one seed on every rank'] / spread['a seed per rank']:.2f}")
