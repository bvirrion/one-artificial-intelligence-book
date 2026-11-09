"""One period of Reddi's example, inside [-1, 1], once Adam's averages have settled: the steps it takes."""
import torch

x = torch.zeros(1, requires_grad=True)
opt = torch.optim.Adam([x], lr=0.001, betas=(0.9, 0.99))
for t in range(1, 101 * 200 + 1):
    x.grad = torch.tensor([1010.0 if t % 101 == 1 else -10.0])
    before = x.item()
    opt.step()
    if t > 101 * 199:
        if t % 101 == 1:
            big, small = x.item() - before, 0.0
        else:
            small += x.item() - before
    with torch.no_grad():
        x.clamp_(-1.0, 1.0)
print("lr 0.001, last period, x kept inside [-1, 1]")
print(f"move during the step with gradient 1010: {big:+.5f}")
print(f"move during the 100 steps with gradient -10: {small:+.5f}")
print(f"net move per period: {big + small:+.5f}")
