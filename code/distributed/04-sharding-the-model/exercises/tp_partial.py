"""Exercise 5: what the all-reduce of Copy's backward adds, simulated in one process, one slice at a time."""
import torch
import torch.nn.functional as F

D, H, ROWS, WORLD = 64, 256, 512, 4
torch.manual_seed(1)
up, down = torch.nn.Linear(D, H), torch.nn.Linear(H, D)
x = torch.randn(ROWS, D, generator=torch.Generator().manual_seed(3), requires_grad=True)
down(F.gelu(up(x))).square().mean().backward()
whole = x.grad.clone()

# the output gradient every rank receives is the same, so fix it, then follow each rank's path alone
y = down(F.gelu(up(x)))
dy = torch.autograd.grad(y.square().mean(), y)[0]
partials = []
for rank in range(WORLD):
    mine = slice(rank * (H // WORLD), (rank + 1) * (H // WORLD))
    xr = x.detach().requires_grad_()
    out = F.linear(F.gelu(F.linear(xr, up.weight[mine], up.bias[mine])), down.weight[:, mine])
    out.backward(dy)
    partials.append(xr.grad)
    print(f"rank {rank} alone: largest |input gradient - whole| {(xr.grad - whole).abs().max():.2e}, "
          f"norm {xr.grad.norm():.2e} of {whole.norm():.2e}")
print(f"sum over the ranks: largest |sum - whole| {(sum(partials) - whole).abs().max():.2e}")
